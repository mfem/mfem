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

#ifndef MFEM_UNIT_FEM_MIXED_SYSTEM_PLAIN_NPC_HPP
#define MFEM_UNIT_FEM_MIXED_SYSTEM_PLAIN_NPC_HPP

#include "mfem.hpp"
#include <vector>

/** @file The PLAIN NPC path -- every batched mode left at its default -- with
    an answer that is arithmetic rather than a second run of the same code.

    **Why this exists, and why it is a header shared by two binaries.** meq
    reports (their M-79) that a whole NPC solve does not survive an
    mfem::Device: Newton takes zero steps where it needs four, and the flux
    disagrees by 4.006e-02, identically across three different trace solvers --
    two of which never touch the device at all. Their configuration turns on
    NONE of this class's batched modes.

    Every existing [DebugDevice] case compares two device-configured arms of
    the same problem against each other, because the Device belongs to the
    binary and no no-Device arm is available inside it; and every one of them
    switches a batched mode on somewhere. Two arms agreeing says nothing when
    the fault is common to both, which is exactly what three trace solvers
    returning the same wrong answer looks like. So the check here is against
    an EXACT solution: the discrete answer is known before the code runs.

    Compiled into unit_tests (no Device) and into debug_device_tests (which
    configures Device("debug")) from this one header, so the two differ in the
    Device and in nothing else. That is the "two TEST_CASEs over one static
    helper" shape this tree already uses for the SuiteSparse BLAS check.

    **The problem, and why the answer is exact.** The mixed Darcy system

        u + grad p = 0        - div u = 0

    on the unit square, with p = x + 2y and therefore u = -(1, 2) constant.
    Both lie in the discrete spaces at any order >= 1 and p restricted to a
    face lies in the trace space, so by consistency of the HDG method the
    discrete solution IS the exact one, to round-off, on ANY mesh. There is no
    discretisation error to hide a defect behind and no mesh refinement to run.

    **The structure is meq's, deliberately.** A domain integrator on the
    potential mass NONLINEAR form with the HDG face stabilization beside it,
    which is what sends MixedSystemForm::EnableHybridization() down its
    `Mnl_p && FaceIntegratorsAreLinear(...)` branch and installs the face
    constraint as the LINEAR c_bfi_p -- the route meq takes. That is this
    branch's own "look for the inert knob" note used as a construction rather
    than as a probe.

    **The inert knob is a blind spot as well as a construction, which is why
    @a mass exists.** A contribution whose correct value is exactly zero is
    indistinguishable from a contribution that was never read back. With
    `mass = 0` the domain term above is arithmetically inert, so on its own
    this case cannot tell a device that evaluates it from one that silently
    drops it -- which is the failure mode it exists to catch.
    Their own fixture puts a constant non-zero F on that integrator and gets
    exactly zero back.

    So `mass = a != 0` adds `a (p, phi)` to the potential row and the matching
    load `a (p_exact, phi)` to g, and BOTH halves are then individually
    detectable:

      * drop the domain term and the discrete problem becomes `lap p = a
        p_exact`, whose solution is not `x + 2y`;
      * drop the load and it becomes `lap p + a p = 0`, whose solution is not
        `x + 2y` either.

    Either way `err_p` leaves round-off, where with `mass = 0` neither could
    move it. **Both halves were checked by dropping them**, which is the only
    thing that makes this arm worth its build: with the domain term dropped
    `err_u` comes back 0.835 to 0.858, with the load dropped 0.739 to 0.754,
    against a threshold of 1e-10 -- and with `mass = 0` dropping either is
    invisible, which is the whole point meq was making. The exact solution is unchanged because `u = -grad p` and
    `-div u + a p = a p_exact` hold pointwise for `p = x + 2y`, and both
    integrands are polynomials the default rules integrate exactly on an
    affine mesh.

    The problem is affine, so ONE NPC step from any starting point is the
    answer; nothing here iterates, and a step that fails to land is a defect
    and not slow convergence.

    **Which route this runs, measured rather than assumed.**
    `CanBatchLinearResidual()` comes back FALSE here at either `mass`, and
    that is the right answer rather than a disappointment: a non-null
    `Mnl_p` makes `IsNonlinear()` true with no flux or block nonlinearity
    beside it, so `Finalize()` picks `LocalOpType::PotNL`, and the predicate
    refuses PotNL outright -- it cannot freeze a gradient to match a frozen
    residual there. So the element loop is the per-element one, which is
    **the same local operator meq runs**, their source integrator being
    genuinely nonlinear and refused by the same predicate one line earlier.
    The case pins it with REQUIRE_FALSE so that a change which silently moved
    this onto the batched route would fail here rather than quietly stop
    being meq's configuration. */
namespace mixed_system_plain_npc
{
using namespace mfem;

inline real_t PExact(const Vector &x) { return x(0) + 2.0 * x(1); }

inline void UExact(const Vector &, Vector &u) { u(0) = -1.0; u(1) = -2.0; }

/// What one plain NPC step produced, and enough to tell HOW it failed.
struct Result
{
   real_t err_u{};      ///< L2 error of the flux against UExact
   real_t err_p{};      ///< L2 error of the potential against PExact
   real_t r0_fields{};  ///< ||initial residual|| on the flux+potential blocks
   real_t r0_trace{};   ///< ||initial residual|| on the trace block
   real_t step{};       ///< ||the Newton increment||, fields and trace
   real_t datum{};      ///< max |essential trace datum|, so it is known nonzero
   real_t load{};       ///< max |g|, so a non-zero source is known to be live
   bool batched_residual{};  ///< whether LinearResidualBatched() is taken
   real_t r0_operator{}; ///< ||F(x0)|| taken THROUGH MixedSystemNPCOperator::Mult
   int its{-1};          ///< Newton iterations, when driven through the operator
   bool converged{};     ///< ... and whether it said so
   bool r_dev_valid{};   ///< is F(x0) still DEVICE-valid straight out of Mult()
   int nonfinite{};     ///< CheckFinite() summed over everything returned
   int trace_size{};
};

/** One NPC step on the problem above at @a order on an @a n by @a n mesh.

    Nothing is set on the hybridization but NPC and the essential boundary:
    AssemblyMode, LocalFactorMode, TraceAssemblyMode and GradientMode are all
    left at their defaults, which is the whole point. @a geom is a parameter
    because meq runs TRIANGLES and every other Darcy device case in this tree
    runs quadrilaterals; the exact solution above is exact on both.

    @a mass is the coefficient on the potential-mass domain term and on the
    load that balances it; see the note above on why zero is not enough on its
    own. The routing does not depend on it -- MassIntegrator is a
    BilinearFormIntegrator at either value -- so the two arms differ in the
    arithmetic and in nothing else. */
/** @a via_operator drives the step through **MixedSystemNPCOperator and
    MixedSystemNPCSolver under a NewtonSolver**, which is the layer a caller
    actually runs: MixedSystemNPCOperator::Mult() is the residual a Newton
    evaluates. Calling NPCResidual() directly skips it, and a fault inside it
    is then invisible to every assertion here. */
inline Result Solve(int order, int n, Element::Type geom, real_t mass = 0.0,
                    bool via_operator = false)
{
   const int dim = 2;
   Mesh mesh = Mesh::MakeCartesian2D(n, n, geom);

   L2_FECollection u_coll(order, dim, BasisType::GaussLobatto);
   L2_FECollection p_coll(order, dim);
   DG_Interface_FECollection t_coll(order, dim);
   FiniteElementSpace Vh(&mesh, &u_coll, dim), Wh(&mesh, &p_coll),
                      Mh(&mesh, &t_coll);

   MixedSystemForm mixed_system(&Vh, &Wh);
   ConstantCoefficient one(1.0), mass_coeff(mass);
   FunctionCoefficient load_coeff([mass](const Vector &x)
   {
      return mass * PExact(x);
   });

   Array<int> all(mesh.bdr_attributes.Max());
   all = 1;

   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          one));

   // The boundary face integrator is read for its MARKER and for nothing
   // else: MixedSystemForm::Assemble() installs the constraint on those attributes,
   // and without one the constraint is interior-only and every element
   // touching the boundary is wrong. Same trap as the Navier-Stokes miniapp's.
   MixedBilinearForm *B = mixed_system.GetFluxDivForm();
   B->AddDomainIntegrator(new VectorDivergenceIntegrator());
   B->AddBdrFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)), all);

   // Everything on the potential block goes on the NONLINEAR form, which is
   // meq's structural decision and is what selects the c_bfi_p route here.
   // The domain term is decisive in the routing at either coefficient, and
   // arithmetically live only at a non-zero one.
   NonlinearForm *Mnl_p = mixed_system.GetPotentialMassNonlinearForm();
   Mnl_p->AddDomainIntegrator(new MassIntegrator(mass_coeff));
   Mnl_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));
   Mnl_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));

   // The load that balances it. Asked for ONLY when it is wanted: the
   // non-const accessors CONSTRUCT the form they return, and merely calling
   // GetPotentialMassForm() is enough to silence a face constraint placed on
   // the nonlinear form.
   if (mass != 0.0)
   {
      mixed_system.GetPotentialRHS()->AddDomainIntegrator(
         new DomainLFIntegrator(load_coeff));
   }

   Array<int> ess_flux;
   mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                    ess_flux);

   MixedSystemHybridization *dh = mixed_system.GetHybridization();
   dh->EnableNPC();
   dh->SetEssentialBC(all);

   mixed_system.Assemble();
   mixed_system.Finalize();

   Result res;
   res.trace_size = Mh.GetVSize();

   // The Dirichlet datum, on the boundary trace dofs. ProjectBdrCoefficient
   // and not ProjectCoefficient: the latter segfaults on a face-based space.
   GridFunction tr(&Mh);
   tr = 0.0;
   FunctionCoefficient pcoeff(PExact);
   tr.ProjectBdrCoefficient(pcoeff, all);

   Vector x_tr(Mh.GetVSize());
   x_tr = 0.0;
   Array<int> bdr_dofs;
   Mh.GetEssentialTrueDofs(all, bdr_dofs);
   for (int i = 0; i < bdr_dofs.Size(); i++)
   {
      const int d = bdr_dofs[i];
      x_tr(d) = tr(d);
      res.datum = std::max(res.datum, std::abs(tr(d)));
   }

   BlockVector b(mixed_system.GetOffsets()), x(mixed_system.GetOffsets());
   b = 0.0;   // f = 0; with mass = 0, g = 0 too and the datum drives it alone

   if (mass != 0.0)
   {
      // **MINUS, and the sign is pinned by the residual's own convention
      // rather than by taste.** LinearResidualBatched() states the potential
      // row as `rp = B u + D p + E x - sgn bp` with `sgn = bsym ? -1 : 1`,
      // and MixedSystemForm's bsymmetrize defaults to TRUE -- so a term that
      // arrives in D with a plus has to arrive in g with a minus. Measured
      // both ways before it was believed: the other sign gives err_u 1.53 and
      // err_p 0.327 where this one gives round-off.
      //
      // SyncAliasMemory() because a block of a BlockVector is an alias with
      // its own validity flags, and a host write through it leaves the base
      // unaware.
      mixed_system.GetPotentialRHS()->Assemble();
      b.GetBlock(1) -= *mixed_system.GetPotentialRHS();
      b.GetBlock(1).SyncAliasMemory(b);
      res.load = b.GetBlock(1).Normlinf();
   }

   // A NON-ZERO start, and it is not arbitrary. From x = 0 with the datum on
   // the boundary trace alone, the trace block of the residual is EXACTLY
   // zero -- the fields are zero, so the interior numerical flux is zero, so
   // the conservativity rows have nothing in them -- and a check on it would
   // assert what the starting point guarantees rather than what the code
   // does. Measured: r0_trace came back 0 at every order and mesh. Starting
   // away from zero puts all three blocks in play. The problem is affine, so
   // one step lands on the answer from anywhere.
   x = 1.0;

   if (via_operator)
   {
      // The recipe documented on MixedSystemNPCOperator, followed exactly.
      Array<int> npc_offs(4);
      npc_offs[0] = 0;
      npc_offs[1] = npc_offs[0] + Vh.GetVSize();
      npc_offs[2] = npc_offs[1] + Wh.GetVSize();
      npc_offs[3] = npc_offs[2] + Mh.GetVSize();

      BlockVector X(npc_offs);
      X.GetBlock(0) = x.GetBlock(0);
      X.GetBlock(1) = x.GetBlock(1);
      X.GetBlock(2) = x_tr;
      X.SyncFromBlocks();

      MixedSystemNPCOperator npc(*dh, npc_offs, b);

      // **The initial residual taken THROUGH the operator**, which is the one
      // quantity meq reports as identically zero. Taken before the solve,
      // because a Newton handed a zero residual reports convergence at
      // iteration zero and leaves the fields at the initial iterate -- so
      // this and @a its below are the two halves of M-79 as assertions.
      Vector R(X.Size());
      // **UseDevice(true), because that is what the caller does.**
      // NewtonSolver::SetOperator() sets it unconditionally on its residual
      // and correction, so a bare Vector here would take the host path and
      // exercise none of what the operator has to get right -- the probe
      // would be measuring a configuration nobody runs.
      R.UseDevice(true);
      R = 0.0;
      npc.Mult(X, R);
      // **Sampled BEFORE any host read, and it asserts where the data IS
      // rather than what it says.** meq's point, and it is a good one: a
      // check that ends in a host read cannot tell "the flags were repaired"
      // from "the data was dragged to the host", because SyncAlias() will
      // migrate device-valid data down and unprotect it. So the one-hop
      // version of MixedSystemNPCOperator::Mult() is accidentally correct at the
      // price of a d2h round trip per residual, and no value-based assertion
      // anywhere can see the difference. This one can.
      res.r_dev_valid = R.GetMemory().DeviceIsValid();
      R.HostRead();
      res.r0_operator = R.Norml2();
      res.nonfinite += R.CheckFinite();

      UMFPackSolver umf;
      MixedSystemNPCSolver lin(umf);
      NewtonSolver newton;
      newton.SetOperator(npc);
      newton.SetSolver(lin);
      newton.SetRelTol(1e-13);
      newton.SetAbsTol(1e-14);
      newton.SetMaxIter(20);
      newton.SetPrintLevel(-1);
      Vector zero(X.Size());
      zero = 0.0;
      newton.Mult(zero, X);
      res.its = newton.GetNumIterations();
      res.converged = newton.GetConverged();

      X.HostRead();
      res.nonfinite += X.CheckFinite();
      res.batched_residual = dh->CanBatchLinearResidual();

      GridFunction qo(&Vh), po(&Wh);
      qo.MakeRef(&Vh, X.GetBlock(0), 0);
      po.MakeRef(&Wh, X.GetBlock(1), 0);
      VectorFunctionCoefficient uc(dim, UExact);
      res.err_u = qo.ComputeL2Error(uc);
      res.err_p = po.ComputeL2Error(pcoeff);
      return res;
   }

   BlockVector r(mixed_system.GetOffsets());
   Vector r_tr, b_tr, dtr;
   dh->NPCResidual(b, x, x_tr, r, r_tr);
   // AFTER the residual: the route builds its cache on first use, so asking
   // before reports the question rather than the answer. Recorded because
   // WHICH route this case exercises is the point of it -- meq's own
   // configuration cannot take this one, their source integrator being
   // genuinely nonlinear.
   res.batched_residual = dh->CanBatchLinearResidual();
   res.r0_fields = r.Norml2();
   res.r0_trace = r_tr.Norml2();

   Operator &S = dh->NPCGradient(x, x_tr);
   dh->NPCReduce(r, r_tr, b_tr);

   dtr.SetSize(b_tr.Size());
   dtr = 0.0;
   {
      SparseMatrix *Sm = dynamic_cast<SparseMatrix*>(&S);
#ifdef MFEM_USE_SUITESPARSE
      if (Sm)
      {
         UMFPackSolver umf(*Sm);
         umf.Mult(b_tr, dtr);
      }
      else
#endif
      {
         std::unique_ptr<GSSmoother> prec;
         if (Sm) { prec.reset(new GSSmoother(*Sm)); }
         GMRESSolver gmres;
         gmres.SetOperator(S);
         if (prec) { gmres.SetPreconditioner(*prec); }
         gmres.SetKDim(200);
         gmres.SetMaxIter(5000);
         gmres.SetRelTol(1e-14);
         gmres.SetAbsTol(0.0);
         gmres.SetPrintLevel(-1);
         gmres.Mult(b_tr, dtr);
      }
   }

   BlockVector dx(mixed_system.GetOffsets());
   dx = 0.0;
   dh->NPCRecover(r, dtr, dx);

   // NPCReduce()/NPCRecover() give the increment to ADD; the sign flip lives
   // in MixedSystemNPCSolver, which is not on this path.
   x += dx;
   x_tr += dtr;
   res.step = std::sqrt(dx.Norml2() * dx.Norml2() + dtr.Norml2() * dtr.Norml2());

   // Norml2() CANNOT see a NaN -- it guards its reduction with fabs(v) > 0,
   // which is false for NaN, so it returns the norm of the remainder and an
   // all-NaN vector reads as zero. Every norm above is therefore worthless
   // until this says so.
   res.nonfinite = x.CheckFinite() + x_tr.CheckFinite() + r.CheckFinite()
                   + r_tr.CheckFinite() + dtr.CheckFinite();

   GridFunction q(&Vh), p(&Wh);
   q.MakeRef(&Vh, x.GetBlock(0), 0);
   p.MakeRef(&Wh, x.GetBlock(1), 0);
   VectorFunctionCoefficient ucoeff(dim, UExact);
   res.err_u = q.ComputeL2Error(ucoeff);
   res.err_p = p.ComputeL2Error(pcoeff);

   return res;
}

/// A potential mass `(c p^3, w)`: nonlinear, so the Jacobian depends on the
/// state and a Jacobian taken at the wrong state is a wrong Jacobian. The
/// affine problem above cannot tell the two apart.
class CubicMass : public NonlinearFormIntegrator
{
public:
   explicit CubicMass(real_t c_) : c(c_) { }

   void AssembleElementVector(const FiniteElement &el,
                              ElementTransformation &Tr,
                              const Vector &elfun, Vector &elvect) override
   {
      const int dof = el.GetDof();
      shape.SetSize(dof);
      elvect.SetSize(dof);
      elvect = 0.0;
      const IntegrationRule &ir = IntRules.Get(el.GetGeomType(),
                                               4*el.GetOrder() + 2);
      for (int q = 0; q < ir.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         Tr.SetIntPoint(&ip);
         el.CalcPhysShape(Tr, shape);
         const real_t u = shape * elfun;
         elvect.Add(ip.weight * Tr.Weight() * c * u * u * u, shape);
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
                                               4*el.GetOrder() + 2);
      for (int q = 0; q < ir.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         Tr.SetIntPoint(&ip);
         el.CalcPhysShape(Tr, shape);
         const real_t u = shape * elfun;
         AddMult_a_VVt(ip.weight * Tr.Weight() * 3.0 * c * u * u, shape, elmat);
      }
   }

private:
   real_t c;
   Vector shape;
};

/// The two Newton runs NonlinearNewton() compares.
struct NewtonAgreement
{
   int its_operator{-1}, its_legs{-1};
   bool converged_operator{}, converged_legs{};
   real_t first_step_operator{}, first_step_legs{};
   real_t diff{};    ///< ||X_operator - X_legs||_inf at the end
   real_t scale{};   ///< ||X_legs||_inf
   int nonfinite{};
};

/** @brief A NONLINEAR NPC solve two ways in one process: through
    MixedSystemNPCOperator + MixedSystemNPCSolver under a NewtonSolver, and through a
    Newton loop written out on the legs (NPCResidual, NPCGradient, NPCReduce,
    a direct trace solve, NPCRecover) on host-synced vectors.

    **This is meq's defect, and the affine Solve() above could not see it.**
    MixedSystemNPCOperator::Mult() and GetGradient() copy the state into @a x_loc's
    BLOCKS; a block is an alias with its own validity flags, so under a Device
    @a x_loc itself went on claiming a stale copy, and the Jacobian was
    assembled at the wrong state. On an affine problem the Jacobian does not
    depend on the state, so a Jacobian at the wrong state is still the right
    one and every assertion passes. meq measured the symptom on their real
    case as a Newton increment 36x too small and 4x the iterations, with the
    answer right in the end -- so a convergence assertion cannot catch it
    either. What catches it is agreement STEP BY STEP with a route that does
    not go through the operator: the first increment and the iteration count.
    Under no Device the two arms are the same arithmetic. */
inline NewtonAgreement NonlinearNewton(int order, int n, Element::Type geom)
{
   const int dim = 2;
   Mesh mesh = Mesh::MakeCartesian2D(n, n, geom);

   L2_FECollection u_coll(order, dim, BasisType::GaussLobatto);
   L2_FECollection p_coll(order, dim);
   DG_Interface_FECollection t_coll(order, dim);
   FiniteElementSpace Vh(&mesh, &u_coll, dim), Wh(&mesh, &p_coll),
                      Mh(&mesh, &t_coll);

   MixedSystemForm mixed_system(&Vh, &Wh);
   ConstantCoefficient one(1.0);
   Array<int> all(mesh.bdr_attributes.Max());
   all = 1;

   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          one));
   MixedBilinearForm *B = mixed_system.GetFluxDivForm();
   B->AddDomainIntegrator(new VectorDivergenceIntegrator());
   B->AddBdrFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)), all);
   NonlinearForm *Mnl_p = mixed_system.GetPotentialMassNonlinearForm();
   Mnl_p->AddDomainIntegrator(new CubicMass(4.0));
   Mnl_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));
   Mnl_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));

   Array<int> ess_flux;
   mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                    ess_flux);
   MixedSystemHybridization *dh = mixed_system.GetHybridization();
   dh->EnableNPC();
   dh->SetEssentialBC(all);
   mixed_system.Assemble();
   mixed_system.Finalize();

   // The datum drives it: p = x + 2y on the boundary, a unit source inside.
   GridFunction tr(&Mh);
   tr = 0.0;
   FunctionCoefficient pcoeff(PExact);
   tr.ProjectBdrCoefficient(pcoeff, all);
   Vector x_tr0(Mh.GetVSize());
   x_tr0 = 0.0;
   Array<int> bdr_dofs;
   Mh.GetEssentialTrueDofs(all, bdr_dofs);
   for (int i = 0; i < bdr_dofs.Size(); i++) { x_tr0(bdr_dofs[i]) = tr(bdr_dofs[i]); }

   BlockVector b(mixed_system.GetOffsets());
   b = 0.0;
   b.GetBlock(1) = -1.0;   // minus: see Solve()'s note on the sign
   b.GetBlock(1).SyncAliasMemory(b);

   Array<int> npc_offs(4);
   npc_offs[0] = 0;
   npc_offs[1] = Vh.GetVSize();
   npc_offs[2] = npc_offs[1] + Wh.GetVSize();
   npc_offs[3] = npc_offs[2] + Mh.GetVSize();

   NewtonAgreement res;
   const real_t rtol = 1e-12;
   const int max_it = 30;

   // ---- the legs, on host-synced vectors: the reference.
   Vector X_legs;
   {
      BlockVector x(mixed_system.GetOffsets()), r(mixed_system.GetOffsets()),
                  dx(mixed_system.GetOffsets());
      x = 1.0;
      Vector x_tr(x_tr0), r_tr, b_tr, dtr;
      real_t r0 = -1.0;
      UMFPackSolver umf;
      for (int it = 0; it <= max_it; it++)
      {
         dh->NPCResidual(b, x, x_tr, r, r_tr);
         r.HostRead(); r_tr.HostRead();
         const real_t nr = std::sqrt(r*r + r_tr*r_tr);
         if (it == 0) { r0 = nr; }
         if (nr <= rtol * r0) { res.its_legs = it; res.converged_legs = true; break; }
         if (it == max_it) { res.its_legs = it; break; }
         Operator &S = dh->NPCGradient(x, x_tr);
         dh->NPCReduce(r, r_tr, b_tr);
         umf.SetOperator(S);
         dtr.SetSize(b_tr.Size());
         dtr = 0.0;
         umf.Mult(b_tr, dtr);
         dh->NPCRecover(r, dtr, dx);
         dx.HostRead(); dtr.HostRead();
         if (it == 0)
         {
            res.first_step_legs = std::sqrt(dx*dx + dtr*dtr);
         }
         x.HostReadWrite();
         x += dx;
         x_tr.HostReadWrite();
         x_tr += dtr;
      }
      X_legs.SetSize(npc_offs.Last());
      BlockVector Xb(X_legs, npc_offs);
      x.HostRead(); x_tr.HostRead();
      Xb.GetBlock(0) = x.GetBlock(0);
      Xb.GetBlock(1) = x.GetBlock(1);
      Xb.GetBlock(2) = x_tr;
      Xb.SyncFromBlocks();
      X_legs.HostRead();
      res.nonfinite += X_legs.CheckFinite();
   }

   // ---- the operator, the layer a caller runs.
   BlockVector X(npc_offs);
   X.GetBlock(0) = 1.0;
   X.GetBlock(1) = 1.0;
   X.GetBlock(2) = x_tr0;
   X.SyncFromBlocks();
   // The Newton state lives where NewtonSolver's work vectors live, as it
   // does for any caller: its update x -= c is a device operation under a
   // Device, so every iterate after the first reaches the operator
   // device-resident.
   X.UseDevice(true);

   MixedSystemNPCOperator npc(*dh, npc_offs, b);
   UMFPackSolver umf;
   MixedSystemNPCSolver lin(umf);
   {
      // The first increment through the operator's own Jacobian.
      Vector c(X.Size()), R(X.Size());
      c.UseDevice(true);
      R.UseDevice(true);
      npc.Mult(X, R);
      lin.SetOperator(npc.GetGradient(X));
      c = 0.0;
      lin.Mult(R, c);
      c.HostRead();
      res.first_step_operator = c.Norml2();
      res.nonfinite += c.CheckFinite();
   }
   NewtonSolver newton;
   newton.SetOperator(npc);
   newton.SetSolver(lin);
   newton.SetRelTol(rtol);
   newton.SetAbsTol(0.0);
   newton.SetMaxIter(max_it);
   newton.SetPrintLevel(-1);
   Vector zero(X.Size());
   zero = 0.0;
   newton.Mult(zero, X);
   res.its_operator = newton.GetNumIterations();
   res.converged_operator = newton.GetConverged();

   X.HostRead();
   res.nonfinite += X.CheckFinite();
   Vector d(X);
   d -= X_legs;
   res.diff = d.Normlinf();
   res.scale = X_legs.Normlinf();
   return res;
}

// MFEM_HOST_DEVICE, and that is not decoration: the law is called from the
// device lambdas below, and nvcc only WARNS (#20011-D) when a host function is
// called from a __host__ __device__ one -- the device then runs whatever it
// runs. Found when the route case was first tagged [GPU]: under CUDA the
// batched arm's potential residual came back entirely non-finite, while
// Device("debug"), which does its arithmetic on the host, saw nothing.
MFEM_HOST_DEVICE inline real_t CallerLaw(real_t u, real_t c)
{ return u + c * u * u * u; }
MFEM_HOST_DEVICE inline real_t CallerDLaw(real_t u, real_t c)
{ return 1.0 + 3.0 * c * u * u; }

/// The caller-integrand fixture's potential mass, `F(u) = u + c u^3` on an
/// explicit rule -- the shape NonlinearGradientBatched() accepts.
class CallerCubicNLF : public NonlinearFormIntegrator
{
   const real_t c;
public:
   CallerCubicNLF(real_t c_, const IntegrationRule *ir)
      : NonlinearFormIntegrator(ir), c(c_) { }
   void AssembleElementVector(const FiniteElement &el, ElementTransformation &Tr,
                              const Vector &elfun, Vector &elvect) override
   {
      const int nd = el.GetDof();
      Vector shape(nd);
      elvect.SetSize(nd);
      elvect = 0.0;
      for (int q = 0; q < IntRule->GetNPoints(); q++)
      {
         const IntegrationPoint &ip = IntRule->IntPoint(q);
         Tr.SetIntPoint(&ip);
         el.CalcShape(ip, shape);
         elvect.Add(ip.weight * Tr.Weight() * CallerLaw(shape * elfun, c), shape);
      }
   }
   void AssembleElementGrad(const FiniteElement &el, ElementTransformation &Tr,
                            const Vector &elfun, DenseMatrix &elmat) override
   {
      const int nd = el.GetDof();
      Vector shape(nd);
      elmat.SetSize(nd);
      elmat = 0.0;
      for (int q = 0; q < IntRule->GetNPoints(); q++)
      {
         const IntegrationPoint &ip = IntRule->IntPoint(q);
         Tr.SetIntPoint(&ip);
         el.CalcShape(ip, shape);
         AddMult_a_VVt(ip.weight * Tr.Weight() * CallerDLaw(shape * elfun, c),
                       shape, elmat);
      }
   }
};

/// What the caller-integrand gradient gave against the element loop.
struct CallerGradientOutcome
{
   bool took_route{};    ///< CanBatchNonlinearGradient() after the call
   real_t worst{}, scale{};
   int nonfinite{};
};

/** @brief The caller-integrand NPC gradient against the element loop's, on
    one discrete problem built twice, compared by applying both operators.

    A copy of test_mixed_system_batched_residual.cpp's fixture, here because that
    file is compiled into unit_tests alone and meq's report is that this
    route FAULTS under Device("debug") -- in NonlinearGradientFinish()'s
    `Df_data += Df_lin_data` -- which only a debug_device_tests case can see. */
inline CallerGradientOutcome CallerGradient(int order,
                                            bool batched_factor = false,
                                            int calls = 1)
{
   const real_t c = 0.35;
   struct Fx
   {
      std::unique_ptr<Mesh> mesh;
      std::unique_ptr<L2_FECollection> u_coll, p_coll;
      std::unique_ptr<DG_Interface_FECollection> t_coll;
      std::unique_ptr<FiniteElementSpace> Vh, Wh, Mh;
      std::unique_ptr<MixedSystemForm> mixed_system;
      ConstantCoefficient one{1.0};
      MixedSystemHybridization *dh{nullptr};
      std::unique_ptr<BlockVector> x;
      Vector x_tr;
   };
   auto build = [&](Fx &F)
   {
      const int dim = 2, n = 4;
      F.mesh.reset(new Mesh(Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL,
                                                  false, 0.8, 1.2)));
      F.u_coll.reset(new L2_FECollection(order, dim, BasisType::GaussLobatto));
      F.p_coll.reset(new L2_FECollection(order, dim));
      F.t_coll.reset(new DG_Interface_FECollection(order, dim));
      F.Vh.reset(new FiniteElementSpace(F.mesh.get(), F.u_coll.get(), dim));
      F.Wh.reset(new FiniteElementSpace(F.mesh.get(), F.p_coll.get()));
      F.Mh.reset(new FiniteElementSpace(F.mesh.get(), F.t_coll.get()));
      F.mixed_system.reset(new MixedSystemForm(F.Vh.get(), F.Wh.get()));
      F.mixed_system->GetFluxDivForm()->AddDomainIntegrator(
         new VectorDivergenceIntegrator());
      F.mixed_system->GetFluxDivForm()->AddBdrFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));
      F.mixed_system->GetFluxMassForm()->AddDomainIntegrator(
         new VectorMassIntegrator(F.one));
      const IntegrationRule &ir = IntRules.Get(Geometry::SQUARE, 2 * order + 3);
      F.mixed_system->GetPotentialMassNonlinearForm()->AddDomainIntegrator(
         new CallerCubicNLF(c, &ir));
      BilinearForm *M_p = F.mixed_system->GetPotentialMassForm();
      M_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(F.one, 1.0));
      M_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(F.one, 1.0));
      Array<int> ess_flux;
      F.mixed_system->EnableHybridization(F.Mh.get(), new NormalTraceJumpIntegrator(),
                                          ess_flux);
      F.dh = F.mixed_system->GetHybridization();
      F.dh->EnableNPC();
      if (batched_factor)
      { F.dh->SetLocalFactorMode(MixedSystemHybridization::LocalFactorMode::Batched); }
      Array<int> all(F.mesh->bdr_attributes.Max());
      all = 1;
      F.dh->SetEssentialBC(all);
      F.mixed_system->Assemble();
      F.mixed_system->Finalize();
      F.x.reset(new BlockVector(F.mixed_system->GetOffsets()));
      for (int i = 0; i < F.x->Size(); i++)
      { (*F.x)(i) = std::sin(0.71 * i + 0.5) + 0.5 * std::cos(0.113 * i); }
      F.x_tr.SetSize(F.Mh->GetVSize());
      for (int i = 0; i < F.x_tr.Size(); i++)
      { F.x_tr(i) = std::sin(0.71 * i + 2.1) + 0.5 * std::cos(0.113 * i); }
   };
   Fx ref, bat;
   build(ref);
   build(bat);

   CallerGradientOutcome out;
   // @a calls > 1 is a Newton's shape: the gradient re-entered at a moved
   // state, with a residual between, on the same hybridization.
   Operator *pG_ref = nullptr, *pG_bat = nullptr;
   for (int k = 0; k < calls; k++)
   {
      if (k > 0)
      {
         *ref.x *= 1.1; *bat.x *= 1.1;
         BlockVector b(ref.mixed_system->GetOffsets()),
                     r(ref.mixed_system->GetOffsets());
         b = 0.0;
         Vector r_tr;
         ref.dh->NPCResidual(b, *ref.x, ref.x_tr, r, r_tr);
         BlockVector rb(bat.mixed_system->GetOffsets());
         Vector rb_tr;
         bat.dh->NPCResidual(b, *bat.x, bat.x_tr, rb, rb_tr,
                             [c] MFEM_HOST_DEVICE (int, int, real_t, real_t,
                                                   real_t u)
         { return CallerLaw(u, c); });
      }
      pG_ref = &ref.dh->NPCGradient(*ref.x, ref.x_tr);
      pG_bat = &bat.dh->NPCGradient(*bat.x, bat.x_tr,
                                    [c] MFEM_HOST_DEVICE (int, int, real_t,
                                                          real_t, real_t u)
      {
         return CallerDLaw(u, c);
      });
   }
   Operator &G_ref = *pG_ref;
   Operator &G_bat = *pG_bat;
   out.took_route = bat.dh->CanBatchNonlinearGradient();
   for (int k = 0; k < 2; k++)
   {
      Vector v(G_ref.Width()), y_ref(G_ref.Height()), y_bat(G_ref.Height());
      for (int i = 0; i < v.Size(); i++) { v(i) = std::sin(0.3 * i + 1.7 * k); }
      G_ref.Mult(v, y_ref);
      G_bat.Mult(v, y_bat);
      y_ref.HostRead();
      y_bat.HostRead();
      out.nonfinite += y_bat.CheckFinite();
      for (int i = 0; i < y_ref.Size(); i++)
      {
         out.worst = std::max(out.worst, std::abs(y_ref(i) - y_bat(i)));
         out.scale = std::max(out.scale, std::abs(y_ref(i)));
      }
   }
   return out;
}


/// What the caller's element-local term gave against the element loop.
struct CallerTermOutcome
{
   bool batched{};          ///< both batched routes taken
   real_t worst_r{}, scale_r{}, worst_g{}, scale_g{};
   real_t without_r{}, without_g{};   ///< the same route, the list emptied
   int nonfinite{};
};

/** @brief CallerCubicNLF leaving out the listed elements, on a rule it keeps
    to itself: Integrator::GetIntRule() is null, so the batched route
    declines and the element loop runs. The element loop's side of a term:
    the integrator leaves out what the caller's integrand leaves out. */
class CallerCubicSkipNLF : public NonlinearFormIntegrator
{
   const real_t c;
   const IntegrationRule &rule;
   const std::vector<char> &skip;
public:
   CallerCubicSkipNLF(real_t c_, const IntegrationRule &ir,
                      const std::vector<char> &skip_)
      : c(c_), rule(ir), skip(skip_) { }
   void AssembleElementVector(const FiniteElement &el, ElementTransformation &Tr,
                              const Vector &elfun, Vector &elvect) override
   {
      const int nd = el.GetDof();
      Vector shape(nd);
      elvect.SetSize(nd);
      elvect = 0.0;
      if (skip[Tr.ElementNo]) { return; }
      for (int q = 0; q < rule.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = rule.IntPoint(q);
         Tr.SetIntPoint(&ip);
         el.CalcShape(ip, shape);
         elvect.Add(ip.weight * Tr.Weight() * CallerLaw(shape * elfun, c), shape);
      }
   }
   void AssembleElementGrad(const FiniteElement &el, ElementTransformation &Tr,
                            const Vector &elfun, DenseMatrix &elmat) override
   {
      const int nd = el.GetDof();
      Vector shape(nd);
      elmat.SetSize(nd);
      elmat = 0.0;
      if (skip[Tr.ElementNo]) { return; }
      for (int q = 0; q < rule.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = rule.IntPoint(q);
         Tr.SetIntPoint(&ip);
         el.CalcShape(ip, shape);
         AddMult_a_VVt(ip.weight * Tr.Weight() * CallerDLaw(shape * elfun, c),
                       shape, elmat);
      }
   }
};

/** @brief meq's cut-element shape: the caller's integrand returning ZERO on
    a mixed list of elements, and those elements' contributions handed in as
    NPCResidual()'s @a rows and NPCGradient()'s @a blocks -- against the
    element loop over the whole law on the same discrete problem.

    @a arm 0 is the batched route; 1 the element loop (the integrator leaving
    the listed elements out, so the batched route declines); 2 the batched
    route through the overloads that take a stabilization callable (the
    fixture has no live face constraint, so it is never called). The term is
    computed on the host, per listed element, by the full law's integrator at
    the state -- what a caller's own rule on that element would give. */
inline CallerTermOutcome CallerElementTerm(int order, int arm)
{
   const real_t c = 0.35;
   const int n = 4, dim = 2;
   const Array<int> list({0, 5, 6, 10, 15});
   std::vector<char> skip(n * n, 0);
   for (int e : list) { skip[e] = 1; }
   const IntegrationRule &ir = IntRules.Get(Geometry::SQUARE, 2 * order + 3);

   struct Fx
   {
      std::unique_ptr<Mesh> mesh;
      std::unique_ptr<L2_FECollection> u_coll, p_coll;
      std::unique_ptr<DG_Interface_FECollection> t_coll;
      std::unique_ptr<FiniteElementSpace> Vh, Wh, Mh;
      std::unique_ptr<MixedSystemForm> mixed_system;
      ConstantCoefficient one{1.0}, src{1.0};
      MixedSystemHybridization *dh{nullptr};
      std::unique_ptr<BlockVector> b, x;
      Vector x_tr;
   };
   // kind 0: the whole law on the rule (the reference, and the batched
   // arms); kind 1: the law leaving the listed elements out, no rule.
   auto build = [&](Fx &F, int kind)
   {
      F.mesh.reset(new Mesh(Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL,
                                                  false, 0.8, 1.2)));
      F.u_coll.reset(new L2_FECollection(order, dim, BasisType::GaussLobatto));
      F.p_coll.reset(new L2_FECollection(order, dim));
      F.t_coll.reset(new DG_Interface_FECollection(order, dim));
      F.Vh.reset(new FiniteElementSpace(F.mesh.get(), F.u_coll.get(), dim));
      F.Wh.reset(new FiniteElementSpace(F.mesh.get(), F.p_coll.get()));
      F.Mh.reset(new FiniteElementSpace(F.mesh.get(), F.t_coll.get()));
      F.mixed_system.reset(new MixedSystemForm(F.Vh.get(), F.Wh.get()));
      F.mixed_system->GetPotentialRHS()->AddDomainIntegrator(
         new DomainLFIntegrator(F.src));
      F.mixed_system->GetFluxDivForm()->AddDomainIntegrator(
         new VectorDivergenceIntegrator());
      F.mixed_system->GetFluxDivForm()->AddBdrFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));
      F.mixed_system->GetFluxMassForm()->AddDomainIntegrator(
         new VectorMassIntegrator(F.one));
      if (kind == 0)
      {
         F.mixed_system->GetPotentialMassNonlinearForm()->AddDomainIntegrator(
            new CallerCubicNLF(c, &ir));
      }
      else
      {
         F.mixed_system->GetPotentialMassNonlinearForm()->AddDomainIntegrator(
            new CallerCubicSkipNLF(c, ir, skip));
      }
      BilinearForm *M_p = F.mixed_system->GetPotentialMassForm();
      M_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(F.one, 1.0));
      M_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(F.one, 1.0));
      Array<int> ess_flux;
      F.mixed_system->EnableHybridization(F.Mh.get(), new NormalTraceJumpIntegrator(),
                                          ess_flux);
      F.dh = F.mixed_system->GetHybridization();
      F.dh->EnableNPC();
      Array<int> all(F.mesh->bdr_attributes.Max());
      all = 1;
      F.dh->SetEssentialBC(all);
      F.mixed_system->Assemble();
      F.mixed_system->Finalize();
      F.b.reset(new BlockVector(F.mixed_system->GetOffsets()));
      *F.b = 0.0;
      F.mixed_system->GetPotentialRHS()->Assemble();
      F.b->GetBlock(1) += *F.mixed_system->GetPotentialRHS();
      F.b->GetBlock(1).SyncAliasMemory(*F.b);
      F.x.reset(new BlockVector(F.mixed_system->GetOffsets()));
      for (int i = 0; i < F.x->Size(); i++)
      { (*F.x)(i) = std::sin(0.71 * i + 0.5) + 0.5 * std::cos(0.113 * i); }
      F.x_tr.SetSize(F.Mh->GetVSize());
      for (int i = 0; i < F.x_tr.Size(); i++)
      { F.x_tr(i) = std::sin(0.71 * i + 2.1) + 0.5 * std::cos(0.113 * i); }
   };
   const int kind = (arm == 1) ? 1 : 0;
   Fx ref, tst, emp;
   build(ref, 0);
   build(tst, kind);
   build(emp, kind);

   // The term, on the host, before any route has touched the state: the
   // whole law's integrator on each listed element, at the state.
   const int nd = ref.Wh->GetFE(0)->GetDof();
   Vector rows(nd * list.Size()), blocks(nd * nd * list.Size());
   {
      CallerCubicNLF law(c, &ir);
      Array<int> vd;
      Vector pe, re;
      DenseMatrix ge;
      for (int k = 0; k < list.Size(); k++)
      {
         const int e = list[k];
         ref.Wh->GetElementVDofs(e, vd);
         ref.x->GetBlock(1).GetSubVector(vd, pe);
         ElementTransformation &T = *ref.mesh->GetElementTransformation(e);
         law.AssembleElementVector(*ref.Wh->GetFE(e), T, pe, re);
         law.AssembleElementGrad(*ref.Wh->GetFE(e), T, pe, ge);
         for (int i = 0; i < nd; i++) { rows(k * nd + i) = re(i); }
         for (int i = 0; i < nd * nd; i++)
         { blocks(k * nd * nd + i) = ge.GetData()[i]; }
      }
   }

   Array<int> mark(n * n);
   for (int e = 0; e < n * n; e++) { mark[e] = skip[e]; }
   const int *mk = mark.Read();
   auto f = [c, mk] MFEM_HOST_DEVICE (int e, int, real_t, real_t, real_t u)
   { return mk[e] ? real_t(0) : CallerLaw(u, c); };
   auto g = [c, mk] MFEM_HOST_DEVICE (int e, int, real_t, real_t, real_t u)
   { return mk[e] ? real_t(0) : CallerDLaw(u, c); };
   auto tau = [] MFEM_HOST_DEVICE (const HDGFacePoint &, real_t *, real_t *)
   { return real_t(0); };
   const Array<int> none;
   const Vector no_rows, no_blocks;

   CallerTermOutcome out;
   BlockVector r_ref(ref.mixed_system->GetOffsets()),
               r_tst(tst.mixed_system->GetOffsets()),
               r_emp(emp.mixed_system->GetOffsets());
   Vector rt_ref, rt_tst, rt_emp;
   ref.dh->NPCResidual(*ref.b, *ref.x, ref.x_tr, r_ref, rt_ref);
   if (arm == 2)
   {
      tst.dh->NPCResidual(*tst.b, *tst.x, tst.x_tr, r_tst, rt_tst, f, tau,
                          list, rows);
      emp.dh->NPCResidual(*emp.b, *emp.x, emp.x_tr, r_emp, rt_emp, f, tau,
                          none, no_rows);
   }
   else
   {
      tst.dh->NPCResidual(*tst.b, *tst.x, tst.x_tr, r_tst, rt_tst, f, list,
                          rows);
      emp.dh->NPCResidual(*emp.b, *emp.x, emp.x_tr, r_emp, rt_emp, f, none,
                          no_rows);
   }
   auto rdiff = [](const BlockVector &a, const Vector &at, const BlockVector &b,
                   const Vector &bt, real_t &scale)
   {
      const real_t *pa = a.HostRead(), *pb = b.HostRead();
      const real_t *qa = at.HostRead(), *qb = bt.HostRead();
      real_t w = 0.;
      for (int i = 0; i < a.Size(); i++)
      {
         w = std::max(w, std::abs(pa[i] - pb[i]));
         scale = std::max(scale, std::abs(pa[i]));
      }
      for (int i = 0; i < at.Size(); i++)
      {
         w = std::max(w, std::abs(qa[i] - qb[i]));
         scale = std::max(scale, std::abs(qa[i]));
      }
      return w;
   };
   out.nonfinite += r_tst.CheckFinite() + rt_tst.CheckFinite();
   out.worst_r = rdiff(r_ref, rt_ref, r_tst, rt_tst, out.scale_r);
   real_t dummy = 0.;
   out.without_r = rdiff(r_ref, rt_ref, r_emp, rt_emp, dummy);
   out.batched = tst.dh->CanBatchNonlinearResidual();

   Operator &G_ref = ref.dh->NPCGradient(*ref.x, ref.x_tr);
   Operator *pG = nullptr;
   if (arm == 2)
   { pG = &tst.dh->NPCGradient(*tst.x, tst.x_tr, g, tau, list, blocks); }
   else { pG = &tst.dh->NPCGradient(*tst.x, tst.x_tr, g, list, blocks); }
   out.batched = out.batched && tst.dh->CanBatchNonlinearGradient();
   std::vector<Vector> y_tst(2);
   for (int k = 0; k < 2; k++)
   {
      Vector v(G_ref.Width()), y_ref(G_ref.Height());
      y_tst[k].SetSize(G_ref.Height());
      for (int i = 0; i < v.Size(); i++) { v(i) = std::sin(0.3 * i + 1.7 * k); }
      G_ref.Mult(v, y_ref);
      pG->Mult(v, y_tst[k]);
      const real_t *a = y_ref.HostRead(), *b = y_tst[k].HostRead();
      out.nonfinite += y_tst[k].CheckFinite();
      for (int i = 0; i < y_ref.Size(); i++)
      {
         out.worst_g = std::max(out.worst_g, std::abs(a[i] - b[i]));
         out.scale_g = std::max(out.scale_g, std::abs(a[i]));
      }
   }
   Operator *pE = nullptr;
   if (arm == 2)
   { pE = &emp.dh->NPCGradient(*emp.x, emp.x_tr, g, tau, none, no_blocks); }
   else { pE = &emp.dh->NPCGradient(*emp.x, emp.x_tr, g, none, no_blocks); }
   for (int k = 0; k < 2; k++)
   {
      Vector v(G_ref.Width()), y_emp(G_ref.Height());
      for (int i = 0; i < v.Size(); i++) { v(i) = std::sin(0.3 * i + 1.7 * k); }
      pE->Mult(v, y_emp);
      const real_t *a = y_tst[k].HostRead(), *b = y_emp.HostRead();
      for (int i = 0; i < y_emp.Size(); i++)
      { out.without_g = std::max(out.without_g, std::abs(a[i] - b[i])); }
   }
   return out;
}

/// What meq's whole route gave against the element loop, step by step.
struct CallerRouteOutcome
{
   bool took_residual{}, took_gradient{}, took_traversal{};
   real_t worst_r{}, scale_r{}, worst_y{}, scale_y{};
   int nonfinite{};
};

/** @brief meq's fully batched NPC route -- the caller's integrand for the
    residual and the gradient, LocalFactorMode::Batched, the blocked
    MixedSystemNPCSolver::ArrayMult() -- against the element loop on the same
    discrete problem, over several Newton-shaped steps.

    CallerGradient() compares the GRADIENT; this compares what is solved with
    it, and does so at a moved state every step, on the same hybridization.
    That is the shape in which a factor or a block left stale-but-valid on one
    side shows -- the batched recover and reduce read the factors the
    gradient left, and a sync that stopped taking them over would hand the
    next step the previous one's. The route's outputs are made device-valid
    on entry, as meq has them, so the copies the solver does NOT make are
    the ones being trusted. */
inline CallerRouteOutcome CallerRoute(int order, int steps, int ncols)
{
   const real_t c = 0.35;
   struct Fx
   {
      std::unique_ptr<Mesh> mesh;
      std::unique_ptr<L2_FECollection> u_coll, p_coll;
      std::unique_ptr<DG_Interface_FECollection> t_coll;
      std::unique_ptr<FiniteElementSpace> Vh, Wh, Mh;
      std::unique_ptr<MixedSystemForm> mixed_system;
      ConstantCoefficient one{1.0};
      MixedSystemHybridization *dh{nullptr};
      std::unique_ptr<BlockVector> x;
      Vector x_tr;
   };
   auto build = [&](Fx &F, bool batched)
   {
      const int dim = 2, n = 4;
      F.mesh.reset(new Mesh(Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL,
                                                  false, 0.8, 1.2)));
      F.u_coll.reset(new L2_FECollection(order, dim, BasisType::GaussLobatto));
      F.p_coll.reset(new L2_FECollection(order, dim));
      F.t_coll.reset(new DG_Interface_FECollection(order, dim));
      F.Vh.reset(new FiniteElementSpace(F.mesh.get(), F.u_coll.get(), dim));
      F.Wh.reset(new FiniteElementSpace(F.mesh.get(), F.p_coll.get()));
      F.Mh.reset(new FiniteElementSpace(F.mesh.get(), F.t_coll.get()));
      F.mixed_system.reset(new MixedSystemForm(F.Vh.get(), F.Wh.get()));
      F.mixed_system->GetFluxDivForm()->AddDomainIntegrator(
         new VectorDivergenceIntegrator());
      F.mixed_system->GetFluxDivForm()->AddBdrFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));
      F.mixed_system->GetFluxMassForm()->AddDomainIntegrator(
         new VectorMassIntegrator(F.one));
      const IntegrationRule &ir = IntRules.Get(Geometry::SQUARE, 2 * order + 3);
      F.mixed_system->GetPotentialMassNonlinearForm()->AddDomainIntegrator(
         new CallerCubicNLF(c, &ir));
      BilinearForm *M_p = F.mixed_system->GetPotentialMassForm();
      M_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(F.one, 1.0));
      M_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(F.one, 1.0));
      Array<int> ess_flux;
      F.mixed_system->EnableHybridization(F.Mh.get(), new NormalTraceJumpIntegrator(),
                                          ess_flux);
      F.dh = F.mixed_system->GetHybridization();
      F.dh->EnableNPC();
      if (batched)
      { F.dh->SetLocalFactorMode(MixedSystemHybridization::LocalFactorMode::Batched); }
      Array<int> all(F.mesh->bdr_attributes.Max());
      all = 1;
      F.dh->SetEssentialBC(all);
      F.mixed_system->Assemble();
      F.mixed_system->Finalize();
      F.x.reset(new BlockVector(F.mixed_system->GetOffsets()));
      for (int i = 0; i < F.x->Size(); i++)
      { (*F.x)(i) = std::sin(0.71 * i + 0.5) + 0.5 * std::cos(0.113 * i); }
      F.x_tr.SetSize(F.Mh->GetVSize());
      for (int i = 0; i < F.x_tr.Size(); i++)
      { F.x_tr(i) = std::sin(0.71 * i + 2.1) + 0.5 * std::cos(0.113 * i); }
   };
   Fx ref, bat;
   build(ref, false);
   build(bat, true);

   const Array<int> &doffs = ref.mixed_system->GetOffsets();
   const int nu = doffs[1], np = doffs[2] - doffs[1], nt = ref.x_tr.Size();
   Array<int> offs({0, nu, nu + np, nu + np + nt}), loc_offs({0, nu, nu + np});
   const int N = offs.Last();

   std::vector<Vector> X(ncols), Yr(ncols), Yb(ncols);
   Array<const Vector *> XP(ncols);
   Array<Vector *> YRP(ncols), YBP(ncols);
   for (int j = 0; j < ncols; j++)
   {
      X[j].SetSize(N);
      for (int i = 0; i < N; i++)
      { X[j](i) = std::sin(0.37 * i + 1.7 * j) + 0.25 * (j + 1) * std::cos(0.11 * i); }
      Yr[j].SetSize(N);
      Yb[j].SetSize(N);
      Yb[j].UseDevice(true);
      XP[j] = &X[j];
      YRP[j] = &Yr[j];
      YBP[j] = &Yb[j];
   }

   UMFPackSolver trace_ref, trace_bat;
   MixedSystemNPCSolver lin_ref(trace_ref), lin_bat(trace_bat);
   BlockVector b(doffs), r_ref(doffs), r_bat(doffs);
   b = 0.0;
   Vector rt_ref, rt_bat;

   CallerRouteOutcome out;
   auto worst = [](const Vector &got, const Vector &want, real_t &w, real_t &s)
   {
      for (int i = 0; i < want.Size(); i++)
      {
         w = std::max(w, std::abs(got(i) - want(i)));
         s = std::max(s, std::abs(want(i)));
      }
   };
   for (int k = 0; k < steps; k++)
   {
      ref.dh->NPCResidual(b, *ref.x, ref.x_tr, r_ref, rt_ref);
      bat.dh->NPCResidual(b, *bat.x, bat.x_tr, r_bat, rt_bat,
                          [c] MFEM_HOST_DEVICE (int, int, real_t, real_t,
                                                real_t u)
      { return CallerLaw(u, c); });
      out.took_residual = bat.dh->CanBatchNonlinearResidual();

      Operator &S_ref = ref.dh->NPCGradient(*ref.x, ref.x_tr);
      Operator &S_bat = bat.dh->NPCGradient(*bat.x, bat.x_tr,
                                            [c] MFEM_HOST_DEVICE (int, int,
                                                                  real_t, real_t,
                                                                  real_t u)
      { return CallerDLaw(u, c); });
      out.took_gradient = bat.dh->CanBatchNonlinearGradient();

      MixedSystemNPCOperator::Jacobian J_ref(*ref.dh, S_ref, offs, loc_offs);
      MixedSystemNPCOperator::Jacobian J_bat(*bat.dh, S_bat, offs, loc_offs);
      lin_ref.SetOperator(J_ref);
      lin_bat.SetOperator(J_bat);
      for (int j = 0; j < ncols; j++) { Yb[j].Write(); }
      lin_ref.ArrayMult(XP, YRP);
      lin_bat.ArrayMult(XP, YBP);
      out.took_traversal = bat.dh->CanBatchNPCTraversal();

      r_ref.HostRead(); r_bat.HostRead(); rt_ref.HostRead(); rt_bat.HostRead();
      out.nonfinite += r_bat.CheckFinite() + rt_bat.CheckFinite();
      worst(r_bat, r_ref, out.worst_r, out.scale_r);
      worst(rt_bat, rt_ref, out.worst_r, out.scale_r);
      for (int j = 0; j < ncols; j++)
      {
         Yr[j].HostRead();
         Yb[j].HostRead();
         out.nonfinite += Yb[j].CheckFinite();
         worst(Yb[j], Yr[j], out.worst_y, out.scale_y);
      }

      // A moved state for the next step, on the same hybridizations.
      *ref.x *= 1.1;
      *bat.x *= 1.1;
   }
   return out;
}

/** @brief CallerCubicNLF with a block added to ONE element's gradient, the
    way meq added its border fold before AddNextGradientCorrection() existed:
    inside AssembleElementGrad(), keyed on ElementTransformation::ElementNo.
    Both pointers are BORROWED, so the case can move the fold between steps;
    an element of -1 is no fold. */
class CallerFoldedNLF : public CallerCubicNLF
{
   const int *fold_el;
   const DenseMatrix *fold;
public:
   CallerFoldedNLF(real_t c_, const IntegrationRule *ir, const int *el,
                   const DenseMatrix *dD)
      : CallerCubicNLF(c_, ir), fold_el(el), fold(dD) { }
   void AssembleElementGrad(const FiniteElement &el, ElementTransformation &Tr,
                            const Vector &elfun, DenseMatrix &elmat) override
   {
      CallerCubicNLF::AssembleElementGrad(el, Tr, elfun, elmat);
      if (Tr.ElementNo == *fold_el) { elmat += *fold; }
   }
};

/// What a queued gradient correction gave against the integrator's own fold.
struct CorrectedGradientOutcome
{
   bool took_gradient{}, took_traversal{};
   /// Corrections still queued after an NPCGradient(), summed over calls.
   int left_queued{};
   int nonfinite{};
   /// The corrected steps: each queued arm against the folded integrator.
   real_t worst_loop{}, worst_bat{}, scale{};
   /// The corrected steps: the uncorrected operator against the folded one.
   real_t moved{};
   /// The final step, nothing queued: each queued arm against an arm that
   /// never queued anything.
   real_t last_loop{}, last_bat{}, last_scale{};
};

/** @brief AddNextGradientCorrection() against the fold meq used to put in
    its integrator, compared through what is SOLVED with the gradient:
    MixedSystemNPCSolver::ArrayMult(), so NPCReduce(), the trace solve and
    NPCRecover() all read the corrected factors.

    Four hybridizations of one problem. `ref` carries the fold in its
    integrator, on the element loop. `loop` and `bat` queue it: `loop` on the
    element loop, `bat` on the caller-integrand batched gradient with
    @a batched_factor choosing the local factorisation. `plain` never
    corrects. Over @a steps steps the fold moves to another element, row and
    weight each step, as meq's does. Then one more step queues nothing. That
    step catches a correction that outlived its call. */
inline CorrectedGradientOutcome CorrectedGradient(int order,
                                                  bool batched_factor,
                                                  int steps, int ncols)
{
   const real_t c = 0.35;
   int fold_el = -1;
   DenseMatrix fold;
   struct Fx
   {
      std::unique_ptr<Mesh> mesh;
      std::unique_ptr<L2_FECollection> u_coll, p_coll;
      std::unique_ptr<DG_Interface_FECollection> t_coll;
      std::unique_ptr<FiniteElementSpace> Vh, Wh, Mh;
      std::unique_ptr<MixedSystemForm> mixed_system;
      ConstantCoefficient one{1.0};
      MixedSystemHybridization *dh{nullptr};
      std::unique_ptr<BlockVector> x;
      Vector x_tr;
   };
   auto build = [&](Fx &F, bool folded, bool batched)
   {
      const int dim = 2, n = 4;
      F.mesh.reset(new Mesh(Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL,
                                                  false, 0.8, 1.2)));
      F.u_coll.reset(new L2_FECollection(order, dim, BasisType::GaussLobatto));
      F.p_coll.reset(new L2_FECollection(order, dim));
      F.t_coll.reset(new DG_Interface_FECollection(order, dim));
      F.Vh.reset(new FiniteElementSpace(F.mesh.get(), F.u_coll.get(), dim));
      F.Wh.reset(new FiniteElementSpace(F.mesh.get(), F.p_coll.get()));
      F.Mh.reset(new FiniteElementSpace(F.mesh.get(), F.t_coll.get()));
      F.mixed_system.reset(new MixedSystemForm(F.Vh.get(), F.Wh.get()));
      F.mixed_system->GetFluxDivForm()->AddDomainIntegrator(
         new VectorDivergenceIntegrator());
      F.mixed_system->GetFluxDivForm()->AddBdrFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));
      F.mixed_system->GetFluxMassForm()->AddDomainIntegrator(
         new VectorMassIntegrator(F.one));
      const IntegrationRule &ir = IntRules.Get(Geometry::SQUARE, 2 * order + 3);
      F.mixed_system->GetPotentialMassNonlinearForm()->AddDomainIntegrator(
         folded ? new CallerFoldedNLF(c, &ir, &fold_el, &fold)
         : new CallerCubicNLF(c, &ir));
      BilinearForm *M_p = F.mixed_system->GetPotentialMassForm();
      M_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(F.one, 1.0));
      M_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(F.one, 1.0));
      Array<int> ess_flux;
      F.mixed_system->EnableHybridization(F.Mh.get(), new NormalTraceJumpIntegrator(),
                                          ess_flux);
      F.dh = F.mixed_system->GetHybridization();
      F.dh->EnableNPC();
      if (batched)
      { F.dh->SetLocalFactorMode(MixedSystemHybridization::LocalFactorMode::Batched); }
      Array<int> all(F.mesh->bdr_attributes.Max());
      all = 1;
      F.dh->SetEssentialBC(all);
      F.mixed_system->Assemble();
      F.mixed_system->Finalize();
      F.x.reset(new BlockVector(F.mixed_system->GetOffsets()));
      for (int i = 0; i < F.x->Size(); i++)
      { (*F.x)(i) = std::sin(0.71 * i + 0.5) + 0.5 * std::cos(0.113 * i); }
      F.x_tr.SetSize(F.Mh->GetVSize());
      for (int i = 0; i < F.x_tr.Size(); i++)
      { F.x_tr(i) = std::sin(0.71 * i + 2.1) + 0.5 * std::cos(0.113 * i); }
   };
   Fx ref, loop, bat, plain;
   build(ref, true, false);
   build(loop, false, false);
   build(bat, false, batched_factor);
   build(plain, false, false);

   const Array<int> &doffs = ref.mixed_system->GetOffsets();
   const int nu = doffs[1], np = doffs[2] - doffs[1], nt = ref.x_tr.Size();
   Array<int> offs({0, nu, nu + np, nu + np + nt}), loc_offs({0, nu, nu + np});
   const int N = offs.Last();
   const int NE = ref.mesh->GetNE();
   const int nd = ref.Wh->GetFE(0)->GetDof();

   std::vector<Vector> X(ncols), Y[4];
   Array<const Vector *> XP(ncols);
   Array<Vector *> YP[4];
   for (int a = 0; a < 4; a++) { Y[a].resize(ncols); YP[a].SetSize(ncols); }
   for (int j = 0; j < ncols; j++)
   {
      X[j].SetSize(N);
      for (int i = 0; i < N; i++)
      { X[j](i) = std::sin(0.37 * i + 1.7 * j) + 0.25 * (j + 1) * std::cos(0.11 * i); }
      XP[j] = &X[j];
      for (int a = 0; a < 4; a++)
      {
         Y[a][j].SetSize(N);
         Y[a][j].UseDevice(a == 2);
         YP[a][j] = &Y[a][j];
      }
   }

   Fx *arms[4] = {&ref, &loop, &bat, &plain};
   UMFPackSolver trace[4];
   std::unique_ptr<MixedSystemNPCSolver> lin[4];
   for (int a = 0; a < 4; a++) { lin[a].reset(new MixedSystemNPCSolver(trace[a])); }
   BlockVector b(doffs), r(doffs);
   b = 0.0;
   Vector r_tr;

   CorrectedGradientOutcome out;
   auto worst = [](const Vector &got, const Vector &want, real_t &w, real_t *s)
   {
      for (int i = 0; i < want.Size(); i++)
      {
         w = std::max(w, std::abs(got(i) - want(i)));
         if (s) { *s = std::max(*s, std::abs(want(i))); }
      }
   };
   for (int k = 0; k <= steps; k++)
   {
      const bool corrected = (k < steps);
      // meq's shape, kappa e_j b^T: one row of one element, re-decided every
      // step. A transposed or misplaced block lands in another row.
      fold_el = corrected ? (5 + 7 * k) % NE : -1;
      fold.SetSize(nd);
      fold = 0.0;
      if (corrected)
      {
         const int row = (1 + 2 * k) % nd;
         for (int i = 0; i < nd; i++)
         { fold(row, i) = 0.02 * (1 + k) * std::sin(0.9 * i + 0.4 * k + 0.3); }
      }

      std::unique_ptr<MixedSystemNPCOperator::Jacobian> J[4];
      for (int a = 0; a < 4; a++)
      {
         Fx &F = *arms[a];
         if (a == 2)
         {
            F.dh->NPCResidual(b, *F.x, F.x_tr, r, r_tr,
                              [c] MFEM_HOST_DEVICE (int, int, real_t, real_t,
                                                    real_t u)
            { return CallerLaw(u, c); });
         }
         else { F.dh->NPCResidual(b, *F.x, F.x_tr, r, r_tr); }

         if (corrected && (a == 1 || a == 2))
         { F.dh->AddNextGradientCorrection(fold_el, fold); }
         Operator *S = nullptr;
         if (a == 2)
         {
            S = &F.dh->NPCGradient(*F.x, F.x_tr,
                                   [c] MFEM_HOST_DEVICE (int, int, real_t, real_t,
                                                         real_t u)
            { return CallerDLaw(u, c); });
            out.took_gradient = F.dh->CanBatchNonlinearGradient();
         }
         else { S = &F.dh->NPCGradient(*F.x, F.x_tr); }
         out.left_queued += F.dh->NumNextGradientCorrections();

         J[a].reset(new MixedSystemNPCOperator::Jacobian(*F.dh, *S, offs, loc_offs));
         lin[a]->SetOperator(*J[a]);
         for (int j = 0; j < ncols; j++) { Y[a][j].Write(); }
         lin[a]->ArrayMult(XP, YP[a]);
         if (a == 2) { out.took_traversal = F.dh->CanBatchNPCTraversal(); }
         for (int j = 0; j < ncols; j++)
         {
            Y[a][j].HostRead();
            out.nonfinite += Y[a][j].CheckFinite();
         }
      }

      for (int j = 0; j < ncols; j++)
      {
         if (corrected)
         {
            worst(Y[1][j], Y[0][j], out.worst_loop, &out.scale);
            worst(Y[2][j], Y[0][j], out.worst_bat, nullptr);
            worst(Y[3][j], Y[0][j], out.moved, nullptr);
         }
         else
         {
            worst(Y[1][j], Y[3][j], out.last_loop, &out.last_scale);
            worst(Y[2][j], Y[3][j], out.last_bat, nullptr);
         }
      }

      for (int a = 0; a < 4; a++) { *arms[a]->x *= 1.1; }
   }
   return out;
}

/** @brief meq's shape of state-dependent stabilization: the integrator's own
    value, or `theta u^2` where that is larger.

    A max() and not a smooth law, because that is what meq installs (tau
    follows the reaction where the reaction would fold the element problem and
    keeps its floor elsewhere), and because a kink is what makes "binds on a
    counted share of the points" a statement a test can make. @a evals and
    @a binds count Eval() calls and how many took the following branch, so a
    case can assert that the branch was reached and that it was not reached
    everywhere -- a stabilization that binds on every point or on none is a
    constant one in disguise. The counters are not thread-safe and nothing here
    threads. */
class FollowingStab : public HDGStabilization
{
public:
   explicit FollowingStab(real_t theta_, bool caller_ = false)
      : theta(theta_), caller(caller_) { }
   bool IsConstant() const override { return false; }
   bool EvaluatedByCaller() const override { return caller; }
   real_t Eval(real_t s, real_t, real_t u, real_t,
               ElementTransformation &) const override
   {
      evals++;
      const real_t f = theta * u * u;
      if (f > s) { binds++; return f; }
      return s;
   }
   void EvalGrad(real_t s, real_t, real_t u, real_t,
                 ElementTransformation &, real_t &d1s,
                 real_t &d2s) const override
   {
      d1s = (theta * u * u > s) ? 2.0 * theta * u : 0.0;
      d2s = 0.0;
   }
   real_t theta;
   bool caller;
   mutable long evals{0}, binds{0};
};

/** @brief A smooth stabilization that depends on the TRACE as well, so that
    d2s is not zero: FollowingStab's is, and a kernel that dropped the trace
    derivative would pass every case built on that one alone. */
class TraceStab : public HDGStabilization
{
public:
   explicit TraceStab(bool caller_ = false, real_t k_ = 1.0)
      : caller(caller_), k(k_) { }
   bool IsConstant() const override { return false; }
   bool EvaluatedByCaller() const override { return caller; }
   real_t Eval(real_t s, real_t, real_t u, real_t uhat,
               ElementTransformation &) const override
   { return k * s * (1.0 + 0.1 * u * u + 0.2 * uhat * uhat); }
   void EvalGrad(real_t s, real_t, real_t u, real_t uhat,
                 ElementTransformation &, real_t &d1s,
                 real_t &d2s) const override
   {
      d1s = k * 0.2 * s * u;
      d2s = k * 0.4 * s * uhat;
   }
   bool caller;
   real_t k;   ///< a scale, so the column case has a parameter that moves tau
};

/** @brief FollowingStab and TraceStab as the caller's DEVICE callables, for
    the seam (HDGFaceStabilizationEval()): the same expressions, a POD
    captured by value. @a kind 0 is FollowingStab's, 1 TraceStab's. */
struct TauCallable
{
   int kind;
   real_t theta, k;
   MFEM_HOST_DEVICE real_t operator()(const HDGFacePoint &pt, real_t *d1s,
                                      real_t *d2s) const
   {
      const real_t s = pt.s_diff, u = pt.u, uh = pt.uhat;
      if (kind == 0)
      {
         const real_t f = theta * u * u;
         const bool bind = f > s;
         if (d1s) { *d1s = bind ? 2.0 * theta * u : 0.0; *d2s = 0.0; }
         return bind ? f : s;
      }
      if (d1s)
      {
         *d1s = k * 0.2 * s * u;
         *d2s = k * 0.4 * s * uh;
      }
      return k * s * (1.0 + 0.1 * u * u + 0.2 * uh * uh);
   }
};

/** @brief A semi-linear problem with a state-dependent face stabilization:
    the HDG diffusion face term on the potential NONLINEAR form under
    MixedSystemForm::FaceConstraintMode::Live (the bilinear route refuses a
    non-constant stabilization), beside CallerCubicNLF's `u + c u^3` on an
    explicit rule. meq's configuration in miniature: their reaction-following
    tau on their Grad-Shafranov source.

    The same @a stab object serves the interior and the boundary faces. The
    datum is p = x + 2y on the boundary and the source a unit load, so the
    solution is O(1) and varies across the mesh, which is what lets a
    `theta u^2` branch bind on part of it. */
struct TauHDG
{
   Mesh mesh;
   L2_FECollection u_coll, p_coll;
   DG_Interface_FECollection t_coll;
   FiniteElementSpace Vh, Wh, Mh;
   MixedSystemForm mixed_system;
   ConstantCoefficient one;
   const IntegrationRule &ir;
   Array<int> ess_flux;
   /// The degree-1 coordinate field and its x component, built when asked.
   std::unique_ptr<H1_FECollection> x_col;
   std::unique_ptr<FiniteElementSpace> x_fes;
   std::unique_ptr<GridFunction> x_gf;
   std::unique_ptr<GridFunctionCoefficient> x_q;

   /// @a face_q, when given, is the face integrators' coefficient in place
   /// of @a one (it must outlive the object); @a coord_q makes it x, as a
   /// GridFunctionCoefficient of this mesh's own coordinate field.
   TauHDG(int n, int order, Element::Type etype,
          const HDGStabilization &stab, real_t c = 0.35,
          Coefficient *face_q = nullptr, bool coord_q = false)
      : mesh(Mesh::MakeCartesian2D(n, n, etype)),
        u_coll(order, 2, BasisType::GaussLobatto), p_coll(order, 2),
        t_coll(order, 2),
        Vh(&mesh, &u_coll, 2), Wh(&mesh, &p_coll), Mh(&mesh, &t_coll),
        mixed_system(&Vh, &Wh), one(1.0),
        ir(IntRules.Get(mesh.GetElementBaseGeometry(0), 2 * order + 3))
   {
      Array<int> all(mesh.bdr_attributes.Max());
      all = 1;
      mixed_system.GetFluxMassForm()->AddDomainIntegrator(
         new VectorMassIntegrator(one));
      MixedBilinearForm *B = mixed_system.GetFluxDivForm();
      B->AddDomainIntegrator(new VectorDivergenceIntegrator());
      B->AddBdrFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)), all);
      NonlinearForm *Mnl_p = mixed_system.GetPotentialMassNonlinearForm();
      Mnl_p->AddDomainIntegrator(new CallerCubicNLF(c, &ir));
      if (coord_q)
      {
         x_col.reset(new H1_FECollection(1, 2));
         x_fes.reset(new FiniteElementSpace(&mesh, x_col.get(), 2));
         x_gf.reset(new GridFunction(x_fes.get()));
         mesh.GetNodes(*x_gf);
         x_q.reset(new GridFunctionCoefficient(x_gf.get(), 1));
         face_q = x_q.get();
      }
      Coefficient &fq = face_q ? *face_q : one;
      auto *fi = new HDGDiffusionIntegrator(fq, 1.0);
      auto *fb = new HDGDiffusionIntegrator(fq, 1.0);
      fi->SetStabilization(stab);
      fb->SetStabilization(stab);
      Mnl_p->AddInteriorFaceIntegrator(fi);
      Mnl_p->AddBdrFaceIntegrator(fb);
      mixed_system.SetFaceConstraintMode(MixedSystemForm::FaceConstraintMode::Live);
      mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                       ess_flux);
   }
};

/// What one Newton solve on TauHDG gave.
struct TauNewtonOutcome
{
   int its{-1};
   bool converged{};
   std::vector<real_t> steps;   ///< |dx| of every Newton step, in order
   Vector X;                    ///< (u, p, trace) at the end
   bool took_face_grad{}, took_face_res{};
   int nonfinite{};
};

/** @brief Newton on TauHDG through the NPC legs (NPCResidual, NPCGradient,
    NPCReduce, a direct trace solve, NPCRecover), in @a mode.

    The legs and not MixedSystemNPCOperator because the legs are where a route is
    chosen and where the state is visible, and because the step norms are the
    comparison: a gradient that is the derivative of something else shows as
    a different step sequence and a different count long before it shows in
    the answer. */
inline TauNewtonOutcome TauNewton(TauHDG &F,
                                  MixedSystemHybridization::AssemblyMode mode,
                                  real_t rtol = 1e-11, int max_it = 25)
{
   MixedSystemHybridization *dh = F.mixed_system.GetHybridization();
   dh->SetAssemblyMode(mode);
   dh->EnableNPC();
   Array<int> all(F.mesh.bdr_attributes.Max());
   all = 1;
   dh->SetEssentialBC(all);
   F.mixed_system.Assemble();
   F.mixed_system.Finalize();

   GridFunction tr(&F.Mh);
   tr = 0.0;
   FunctionCoefficient pcoeff(PExact);
   tr.ProjectBdrCoefficient(pcoeff, all);
   Vector x_tr(F.Mh.GetVSize());
   x_tr = 0.0;
   Array<int> bdr_dofs;
   F.Mh.GetEssentialTrueDofs(all, bdr_dofs);
   for (int i = 0; i < bdr_dofs.Size(); i++)
   { x_tr(bdr_dofs[i]) = tr(bdr_dofs[i]); }

   BlockVector b(F.mixed_system.GetOffsets());
   b = 0.0;
   b.GetBlock(1) = -1.0;
   b.GetBlock(1).SyncAliasMemory(b);

   TauNewtonOutcome out;
   BlockVector x(F.mixed_system.GetOffsets()), r(F.mixed_system.GetOffsets()),
               dx(F.mixed_system.GetOffsets());
   x = 1.0;
   Vector r_tr, b_tr, dtr;
   real_t r0 = -1.0;
   UMFPackSolver umf;
   for (int it = 0; it <= max_it; it++)
   {
      dh->NPCResidual(b, x, x_tr, r, r_tr);
      out.took_face_res = out.took_face_res || dh->CanBatchNLFaceResidual();
      r.HostRead(); r_tr.HostRead();
      out.nonfinite += r.CheckFinite() + r_tr.CheckFinite();
      const real_t nr = std::sqrt(r*r + r_tr*r_tr);
      if (it == 0) { r0 = nr; }
      if (nr <= rtol * r0) { out.its = it; out.converged = true; break; }
      if (it == max_it) { out.its = it; break; }
      Operator &S = dh->NPCGradient(x, x_tr);
      out.took_face_grad = out.took_face_grad || dh->CanBatchNLFaceGrad();
      dh->NPCReduce(r, r_tr, b_tr);
      umf.SetOperator(S);
      dtr.SetSize(b_tr.Size());
      dtr = 0.0;
      umf.Mult(b_tr, dtr);
      dh->NPCRecover(r, dtr, dx);
      dx.HostRead(); dtr.HostRead();
      out.steps.push_back(std::sqrt(dx*dx + dtr*dtr));
      x.HostReadWrite();
      x += dx;
      x_tr.HostReadWrite();
      x_tr += dtr;
   }
   x.HostRead(); x_tr.HostRead();
   out.X.SetSize(x.Size() + x_tr.Size());
   for (int i = 0; i < x.Size(); i++) { out.X(i) = x(i); }
   for (int i = 0; i < x_tr.Size(); i++) { out.X(x.Size() + i) = x_tr(i); }
   out.nonfinite += out.X.CheckFinite();
   return out;
}

/// Assemble TauHDG for NPC and give it the boundary datum and the load.
inline void TauSetup(TauHDG &F, Vector &x_tr0, BlockVector &b,
                     bool batched_factor)
{
   MixedSystemHybridization *dh = F.mixed_system.GetHybridization();
   dh->EnableNPC();
   if (batched_factor)
   { dh->SetLocalFactorMode(MixedSystemHybridization::LocalFactorMode::Batched); }
   Array<int> all(F.mesh.bdr_attributes.Max());
   all = 1;
   dh->SetEssentialBC(all);
   F.mixed_system.Assemble();
   F.mixed_system.Finalize();

   GridFunction tr(&F.Mh);
   tr = 0.0;
   FunctionCoefficient pcoeff(PExact);
   tr.ProjectBdrCoefficient(pcoeff, all);
   x_tr0.SetSize(F.Mh.GetVSize());
   x_tr0 = 0.0;
   Array<int> bdr_dofs;
   F.Mh.GetEssentialTrueDofs(all, bdr_dofs);
   for (int i = 0; i < bdr_dofs.Size(); i++)
   { x_tr0(bdr_dofs[i]) = tr(bdr_dofs[i]); }

   b.Update(F.mixed_system.GetOffsets());
   b = 0.0;
   b.GetBlock(1) = -1.0;
   b.GetBlock(1).SyncAliasMemory(b);
}

/// What the caller's face stabilization seam gave against the element loop.
struct TauSeamOutcome
{
   bool took_res{}, took_grad{}, took_face{};
   int np{}, n_active{}, nq{};
   long evals{}, binds{};
   real_t worst_r{}, scale_r{};          ///< residual, both rows
   real_t worst_S{}, scale_S{};          ///< reduced operator on a vector
   real_t worst_blk{}, scale_blk{};      ///< every face's E, G and H
   real_t worst_red{}, scale_red{};      ///< NPCReduce and NPCRecover
   int its_ref{-1}, its_seam{-1};
   bool conv_ref{}, conv_seam{};
   real_t worst_step{};                  ///< relative, per Newton step
   real_t worst_X{}, scale_X{};
   int nonfinite{};
};

/** @brief The caller's face stabilization seam against the element loop, on
    TauHDG built twice: the reference through NPCResidual()/NPCGradient()
    with no callables -- the element loop, evaluating the stabilization's
    Eval() and EvalGrad() on the host -- and the seam through the overloads
    that take the integrand, its derivative and @a kind's TauCallable.

    One state first, where everything the face term feeds is compared: the
    residual's two rows, every face's E, G and H (interior faces both sides,
    boundary faces their one), the reduced operator applied to a vector, and
    NPCReduce()/NPCRecover() from it. Then a whole Newton solve each way,
    step by step and count for count -- meq's acceptance. @a batched_factor
    puts the seam arm on LocalFactorMode::Batched, which is meq's route.
    Under Device("debug") (the debug_device_tests binary) the seam arm's
    kernels run on the debug device and every host read is checked. */
inline TauSeamOutcome TauSeam(int order, Element::Type etype, int kind,
                              bool batched_factor, bool caller = true)
{
   const real_t c = 0.35, theta = 3.0;
   FollowingStab fr(theta, caller), fs(theta, caller);
   TraceStab tr_(caller), ts(caller);
   const HDGStabilization &sr = kind ? (const HDGStabilization &)tr_ : fr;
   const HDGStabilization &ss = kind ? (const HDGStabilization &)ts : fs;
   TauHDG R(4, order, etype, sr, c), S(4, order, etype, ss, c);
   Vector x_tr0, x_tr0s;
   BlockVector b, bs;
   TauSetup(R, x_tr0, b, false);
   TauSetup(S, x_tr0s, bs, batched_factor);
   MixedSystemHybridization *dr = R.mixed_system.GetHybridization();
   MixedSystemHybridization *ds = S.mixed_system.GetHybridization();

   const TauCallable tau{kind, theta, 1.0};
   auto f = [c] MFEM_HOST_DEVICE (int, int, real_t, real_t, real_t u)
   { return CallerLaw(u, c); };
   auto g = [c] MFEM_HOST_DEVICE (int, int, real_t, real_t, real_t u)
   { return CallerDLaw(u, c); };

   TauSeamOutcome out;
   auto worst = [](const Vector &got, const Vector &want, real_t &w, real_t &sc)
   {
      got.HostRead();
      want.HostRead();
      for (int i = 0; i < want.Size(); i++)
      {
         w = std::max(w, std::abs(got(i) - want(i)));
         sc = std::max(sc, std::abs(want(i)));
      }
   };

   // ---- one state, everything the face term feeds.
   {
      BlockVector x(R.mixed_system.GetOffsets());
      for (int i = 0; i < x.Size(); i++)
      { x(i) = 1.0 + 0.5 * std::sin(0.71 * i + 0.5) + 0.3 * std::cos(0.113 * i); }
      Vector x_tr(x_tr0);
      for (int i = 0; i < x_tr.Size(); i++)
      { x_tr(i) += 1.0 + 0.4 * std::sin(0.37 * i + 2.1); }

      BlockVector rr(R.mixed_system.GetOffsets()), rs(R.mixed_system.GetOffsets());
      Vector rtr, rts;
      dr->NPCResidual(b, x, x_tr, rr, rtr);
      ds->NPCResidual(bs, x, x_tr, rs, rts, f, tau);
      out.took_res = ds->CanBatchNonlinearResidual(true);
      out.took_face = ds->CanBatchFaceStabilization();
      worst(rs, rr, out.worst_r, out.scale_r);
      worst(rts, rtr, out.worst_r, out.scale_r);
      out.nonfinite += rs.CheckFinite() + rts.CheckFinite();

      Operator &Sr = dr->NPCGradient(x, x_tr);
      Operator &Ss = ds->NPCGradient(x, x_tr, g, tau);
      out.took_grad = ds->CanBatchNonlinearGradient(true);
      Vector v(Sr.Width()), Svr(Sr.Height()), Svs(Ss.Height());
      for (int i = 0; i < v.Size(); i++) { v(i) = std::cos(0.53 * i + 0.2); }
      Sr.Mult(v, Svr);
      Ss.Mult(v, Svs);
      worst(Svs, Svr, out.worst_S, out.scale_S);
      out.nonfinite += Svs.CheckFinite();

      Mesh &mesh = R.mesh;
      DenseMatrix Mr, Ms;
      Vector vr, vs;
      auto blk = [&](const DenseMatrix &A, const DenseMatrix &B)
      {
         vr.SetDataAndSize(const_cast<real_t*>(A.GetData()), A.Height()*A.Width());
         vs.SetDataAndSize(const_cast<real_t*>(B.GetData()), B.Height()*B.Width());
         if (vr.Size() != vs.Size()) { out.nonfinite++; return; }
         worst(vs, vr, out.worst_blk, out.scale_blk);
      };
      for (int fc = 0; fc < mesh.GetNumFaces(); fc++)
      {
         const int nsides = mesh.FaceIsInterior(fc) ? 2 : 1;
         for (int side = 0; side < nsides; side++)
         {
            dr->GetFaceE(fc, side, Mr); ds->GetFaceE(fc, side, Ms); blk(Mr, Ms);
            dr->GetFaceG(fc, side, Mr); ds->GetFaceG(fc, side, Ms); blk(Mr, Ms);
         }
         dr->GetFaceH(fc, Mr); ds->GetFaceH(fc, Ms); blk(Mr, Ms);
      }

      Vector btr_r, btr_s;
      dr->NPCReduce(rr, rtr, btr_r);
      ds->NPCReduce(rs, rts, btr_s);
      worst(btr_s, btr_r, out.worst_red, out.scale_red);
      Vector step(btr_r.Size());
      for (int i = 0; i < step.Size(); i++) { step(i) = std::sin(0.29 * i); }
      BlockVector dxr(R.mixed_system.GetOffsets()), dxs(R.mixed_system.GetOffsets());
      dr->NPCRecover(rr, step, dxr);
      ds->NPCRecover(rs, step, dxs);
      worst(dxs, dxr, out.worst_red, out.scale_red);
      out.nonfinite += dxs.CheckFinite() + btr_s.CheckFinite();

      Array<int> pel, pface, pact;
      Vector pcoord;
      if (ds->FaceStabilizationPoints(pel, pface, pact, pcoord, out.nq))
      {
         out.np = pel.Size();
         for (int p = 0; p < pact.Size(); p++) { out.n_active += pact[p]; }
      }
   }

   // ---- Newton, each way, from the same start.
   auto newton = [&](TauHDG &F, const Vector &xt0, const BlockVector &bb,
                     bool seam, int &its, bool &conv,
                     std::vector<real_t> &steps, Vector &X)
   {
      MixedSystemHybridization *dh = F.mixed_system.GetHybridization();
      BlockVector x(F.mixed_system.GetOffsets()), r(F.mixed_system.GetOffsets()),
                  dx(F.mixed_system.GetOffsets());
      x = 1.0;
      Vector x_tr(xt0), r_tr, b_tr, dtr;
      real_t r0 = -1.0;
      UMFPackSolver umf;
      const int max_it = 25;
      for (int it = 0; it <= max_it; it++)
      {
         if (seam) { dh->NPCResidual(bb, x, x_tr, r, r_tr, f, tau); }
         else { dh->NPCResidual(bb, x, x_tr, r, r_tr); }
         r.HostRead(); r_tr.HostRead();
         const real_t nr = std::sqrt(r*r + r_tr*r_tr);
         if (it == 0) { r0 = nr; }
         if (nr <= 1e-11 * r0) { its = it; conv = true; break; }
         if (it == max_it) { its = it; break; }
         Operator &Sg = seam ? dh->NPCGradient(x, x_tr, g, tau)
                        : dh->NPCGradient(x, x_tr);
         dh->NPCReduce(r, r_tr, b_tr);
         umf.SetOperator(Sg);
         dtr.SetSize(b_tr.Size());
         dtr = 0.0;
         umf.Mult(b_tr, dtr);
         dh->NPCRecover(r, dtr, dx);
         dx.HostRead(); dtr.HostRead();
         steps.push_back(std::sqrt(dx*dx + dtr*dtr));
         x.HostReadWrite();
         x += dx;
         x_tr.HostReadWrite();
         x_tr += dtr;
      }
      x.HostRead(); x_tr.HostRead();
      X.SetSize(x.Size() + x_tr.Size());
      for (int i = 0; i < x.Size(); i++) { X(i) = x(i); }
      for (int i = 0; i < x_tr.Size(); i++) { X(x.Size() + i) = x_tr(i); }
   };
   std::vector<real_t> st_r, st_s;
   Vector Xr, Xs;
   newton(R, x_tr0, b, false, out.its_ref, out.conv_ref, st_r, Xr);
   newton(S, x_tr0s, bs, true, out.its_seam, out.conv_seam, st_s, Xs);
   out.nonfinite += Xs.CheckFinite();
   if (st_r.size() != st_s.size()) { out.worst_step = 1e300; }
   else
   {
      for (size_t k = 0; k < st_r.size(); k++)
      {
         out.worst_step = std::max(out.worst_step, std::abs(st_s[k] - st_r[k])
                                   / std::max(st_r[k], real_t(1.0)));
      }
   }
   worst(Xs, Xr, out.worst_X, out.scale_X);
   out.evals = fr.evals;
   out.binds = fr.binds;
   return out;
}

/// The seam with its point tables taken on the device against the host.
struct TauTablesOutcome
{
   bool dev_a{}, dev_b{};                ///< HDGFaceStabTablesOnDevice()
   bool took_a{}, took_b{};              ///< CanBatchFaceStabilization()
   int np{};
   real_t worst_P{}, scale_P{};          ///< the pairs' physical points
   real_t worst_r{}, scale_r{};          ///< residual, both rows
   real_t worst_S{}, scale_S{};          ///< reduced operator on a vector
   int nonfinite{};
};

/** @brief The face stabilization seam on TauHDG built twice with the same
    face coefficient VALUES, once in a form HDGFaceStabTablesOnDevice() takes
    (arm a: tables from HDGFaceStabTablesDevice()) and once as a
    FunctionCoefficient only the host can evaluate (arm b: the host loop of
    BuildFaceStabTables()). @a kind 0: the constant 1.7. @a kind 1: the
    coordinate x, as a GridFunctionCoefficient of the degree-1 coordinate
    field against `x(0)` -- equal in exact arithmetic, not to the bit (see
    HDGCoefficientOnDevice()). Compared: the pairs' points, the residual's two
    rows and the reduced gradient applied to a vector. */
inline TauTablesOutcome TauTables(int order, Element::Type etype, int kind,
                                  bool batched_factor)
{
   const real_t c = 0.35, theta = 3.0;
   FollowingStab sa(theta, true), sb(theta, true);
   // The coefficients first: TauHDG holds them by pointer.
   ConstantCoefficient ca(1.7);
   FunctionCoefficient cb_const([](const Vector &) { return 1.7; });
   FunctionCoefficient cb_x([](const Vector &x) { return x(0); });
   Coefficient *qb = kind ? (Coefficient*)&cb_x : (Coefficient*)&cb_const;
   std::unique_ptr<TauHDG> A(kind ? new TauHDG(4, order, etype, sa, c,
                                               nullptr, true)
                             : new TauHDG(4, order, etype, sa, c, &ca));
   std::unique_ptr<TauHDG> B(new TauHDG(4, order, etype, sb, c, qb));
   Coefficient *qa = kind ? (Coefficient*)A->x_q.get() : (Coefficient*)&ca;

   Vector x_tra, x_trb;
   BlockVector ba, bb;
   TauSetup(*A, x_tra, ba, batched_factor);
   TauSetup(*B, x_trb, bb, batched_factor);
   MixedSystemHybridization *da = A->mixed_system.GetHybridization();
   MixedSystemHybridization *db = B->mixed_system.GetHybridization();

   TauTablesOutcome out;
   {
      NonlinearForm *Ma = A->mixed_system.GetPotentialMassNonlinearForm();
      NonlinearForm *Mb = B->mixed_system.GetPotentialMassNonlinearForm();
      auto *fa = dynamic_cast<HDGDiffusionIntegrator*>(
                    Ma->GetInteriorFaceIntegrators()[0]);
      auto *fb = dynamic_cast<HDGDiffusionIntegrator*>(
                    Mb->GetInteriorFaceIntegrators()[0]);
      out.dev_a = fa && fa->GetCoefficient() == qa
                  && HDGFaceStabTablesOnDevice(*fa, A->Wh);
      out.dev_b = fb && HDGFaceStabTablesOnDevice(*fb, B->Wh);
   }

   const TauCallable tau{0, theta, 1.0};
   auto f = [c] MFEM_HOST_DEVICE (int, int, real_t, real_t, real_t u)
   { return CallerLaw(u, c); };
   auto g = [c] MFEM_HOST_DEVICE (int, int, real_t, real_t, real_t u)
   { return CallerDLaw(u, c); };
   auto worst = [](const Vector &got, const Vector &want, real_t &w, real_t &sc)
   {
      got.HostRead();
      want.HostRead();
      for (int i = 0; i < want.Size(); i++)
      {
         w = std::max(w, std::abs(got(i) - want(i)));
         sc = std::max(sc, std::abs(want(i)));
      }
   };

   BlockVector x(A->mixed_system.GetOffsets());
   for (int i = 0; i < x.Size(); i++)
   { x(i) = 1.0 + 0.5 * std::sin(0.71 * i + 0.5) + 0.3 * std::cos(0.113 * i); }
   Vector x_tr(x_tra);
   for (int i = 0; i < x_tr.Size(); i++)
   { x_tr(i) += 1.0 + 0.4 * std::sin(0.37 * i + 2.1); }

   BlockVector ra(A->mixed_system.GetOffsets()), rb(A->mixed_system.GetOffsets());
   Vector rtra, rtrb;
   da->NPCResidual(ba, x, x_tr, ra, rtra, f, tau);
   db->NPCResidual(bb, x, x_tr, rb, rtrb, f, tau);
   out.took_a = da->CanBatchFaceStabilization();
   out.took_b = db->CanBatchFaceStabilization();
   worst(ra, rb, out.worst_r, out.scale_r);
   worst(rtra, rtrb, out.worst_r, out.scale_r);
   out.nonfinite += ra.CheckFinite() + rtra.CheckFinite();

   Operator &Sa = da->NPCGradient(x, x_tr, g, tau);
   Operator &Sb = db->NPCGradient(x, x_tr, g, tau);
   Vector v(Sb.Width()), Sva(Sa.Height()), Svb(Sb.Height());
   for (int i = 0; i < v.Size(); i++) { v(i) = std::cos(0.53 * i + 0.2); }
   Sa.Mult(v, Sva);
   Sb.Mult(v, Svb);
   worst(Sva, Svb, out.worst_S, out.scale_S);
   out.nonfinite += Sva.CheckFinite();

   Array<int> pel, pface, pact, qel, qface, qact;
   Vector pa, pb;
   int nqa = 0, nqb = 0;
   if (da->FaceStabilizationPoints(pel, pface, pact, pa, nqa)
       && db->FaceStabilizationPoints(qel, qface, qact, pb, nqb)
       && nqa == nqb && pa.Size() == pb.Size())
   {
      out.np = pel.Size();
      worst(pa, pb, out.worst_P, out.scale_P);
   }
   else { out.nonfinite++; }
   return out;
}

/// What the face stabilization column gave against the residual it differentiates.
struct TauColumnOutcome
{
   bool took{};
   real_t worst{}, scale{};
   int nonfinite{};
};

/** @brief NPCFaceStabilizationColumn() against the residual it is the
    derivative of, with no finite difference: TraceStab is LINEAR in its
    scale k, so NPCResidual(k1) - NPCResidual(k0) is exactly (k1 - k0) times
    the column taken with sigma = TraceStab at k = 1, to round-off. The
    residuals are the element loop's, so the column is checked against the
    route that does not share its code. */
inline TauColumnOutcome TauColumn(int order, Element::Type etype)
{
   const real_t c = 0.35, k0 = 0.7, k1 = 1.3;
   TraceStab st(true, k0);
   TauHDG F(4, order, etype, st, c);
   Vector x_tr0;
   BlockVector b;
   TauSetup(F, x_tr0, b, false);
   MixedSystemHybridization *dh = F.mixed_system.GetHybridization();

   BlockVector x(F.mixed_system.GetOffsets());
   for (int i = 0; i < x.Size(); i++)
   { x(i) = 1.0 + 0.5 * std::sin(0.71 * i + 0.5) + 0.3 * std::cos(0.113 * i); }
   Vector x_tr(x_tr0);
   for (int i = 0; i < x_tr.Size(); i++) { x_tr(i) += 0.8 * std::sin(0.37 * i); }

   BlockVector r0(F.mixed_system.GetOffsets()), r1(F.mixed_system.GetOffsets()),
               col(F.mixed_system.GetOffsets());
   Vector rt0, rt1, colt;
   st.k = k0;
   dh->NPCResidual(b, x, x_tr, r0, rt0);
   st.k = k1;
   dh->NPCResidual(b, x, x_tr, r1, rt1);
   const TauCallable sigma{1, 0.0, 1.0};
   TauColumnOutcome out;
   out.took = dh->NPCFaceStabilizationColumn(x, x_tr, col, colt, sigma);
   r0.HostRead(); r1.HostRead(); col.HostRead();
   rt0.HostRead(); rt1.HostRead(); colt.HostRead();
   out.nonfinite = col.CheckFinite() + colt.CheckFinite();
   auto cmp = [&](const Vector &a1, const Vector &a0, const Vector &cl)
   {
      for (int i = 0; i < cl.Size(); i++)
      {
         const real_t want = (a1(i) - a0(i)) / (k1 - k0);
         out.worst = std::max(out.worst, std::abs(cl(i) - want));
         out.scale = std::max(out.scale, std::abs(want));
      }
   };
   cmp(r1, r0, col);
   cmp(rt1, rt0, colt);
   return out;
}

/** @brief FollowingStab with meq's FREEZE: while @a frozen is set the
    stabilization reads the potential from it at the transformation's point
    instead of from its argument, and says IsConstant(), which is what lets
    the per-element reconstruction take it today (meq's
    ReactionFollowingStabilization::freeze()). */
class FreezableFollowingStab : public FollowingStab
{
public:
   using FollowingStab::FollowingStab;
   bool IsConstant() const override { return frozen != nullptr; }
   real_t Eval(real_t s, real_t un, real_t u, real_t uhat,
               ElementTransformation &T) const override
   {
      const real_t uu = frozen ? frozen->GetValue(T, T.GetIntPoint()) : u;
      return FollowingStab::Eval(s, un, uu, uhat, T);
   }
   void EvalGrad(real_t s, real_t un, real_t u, real_t uhat,
                 ElementTransformation &T, real_t &d1s,
                 real_t &d2s) const override
   {
      if (frozen) { d1s = 0.; d2s = 0.; return; }
      FollowingStab::EvalGrad(s, un, u, uhat, T, d1s, d2s);
   }
   const GridFunction *frozen{nullptr};
};

/// What the batched reconstruction from a frozen table gave.
struct TauReconOutcome
{
   bool froze{}, took{}, ref_took{};
   long binds{}, evals{};
   real_t worst{}, scale{};
   int nonfinite{};
};

/** @brief meq's request (4): the batched reconstruction with a
    state-dependent stabilization FROZEN AS DATA -- the caller's callable
    evaluated once at the solved state through
    MixedSystemHybridization::FreezeFaceStabilization() -- against the per-element
    reconstruction with the stabilization frozen the way meq does it today,
    on the host, through IsConstant() and a GridFunction. Both reconstruct
    the same solution, which is TauHDG solved once by Newton. */
inline TauReconOutcome TauRecon(int order, Element::Type etype)
{
   using AM = MixedSystemHybridization::AssemblyMode;
   const real_t c = 0.35, theta = 3.0;
   FreezableFollowingStab sa(theta, true), sb(theta, true);
   TauHDG A(4, order, etype, sa, c), B(4, order, etype, sb, c);
   const TauNewtonOutcome sol = TauNewton(A, AM::Serial);
   TauReconOutcome out;
   if (!sol.converged) { out.nonfinite = 1; return out; }
   Vector x_trB;
   BlockVector bB;
   TauSetup(B, x_trB, bB, false);

   const Array<int> &offs = A.mixed_system.GetOffsets();
   BlockVector x(offs);
   for (int i = 0; i < x.Size(); i++) { x(i) = sol.X(i); }
   Vector x_tr(sol.X.Size() - x.Size());
   for (int i = 0; i < x_tr.Size(); i++) { x_tr(i) = sol.X(x.Size() + i); }

   // A: meq's way. The stabilization frozen at p_h on the host, per element.
   GridFunction ph(&A.Wh);
   ph = x.GetBlock(1);
   sa.frozen = &ph;
   sa.evals = sa.binds = 0;
   A.mixed_system.GetHybridization()->SetAssemblyMode(AM::Serial);
   GridFunction utA, uA, pA, trA;
   A.mixed_system.Reconstruct(x, x_tr, utA, uA, pA, trA);
   out.ref_took = A.mixed_system.CanBatchReconstruction(utA, uA, pA, trA);
   out.binds = sa.binds;
   out.evals = sa.evals;

   // B: the callable, frozen as data, and the batched route.
   MixedSystemHybridization *dh = B.mixed_system.GetHybridization();
   const TauCallable tau{0, theta, 1.0};
   out.froze = dh->FreezeFaceStabilization(x.GetBlock(1), x_tr, tau);
   dh->SetAssemblyMode(AM::Batched);
   GridFunction utB, uB, pB, trB;
   B.mixed_system.Reconstruct(x, x_tr, utB, uB, pB, trB);
   out.took = B.mixed_system.CanBatchReconstruction(utB, uB, pB, trB);

   for (GridFunction *g : {&uA, &pA, &trA, &uB, &pB, &trB}) { g->HostRead(); }
   out.nonfinite = uB.CheckFinite() + pB.CheckFinite() + trB.CheckFinite();
   auto cmp = [&](const Vector &b, const Vector &a)
   {
      if (a.Size() != b.Size()) { out.nonfinite++; return; }
      for (int i = 0; i < a.Size(); i++)
      {
         out.worst = std::max(out.worst, std::abs(b(i) - a(i)));
         out.scale = std::max(out.scale, std::abs(a(i)));
      }
   };
   cmp(uB, uA);
   cmp(pB, pA);
   cmp(trB, trA);
   return out;
}

/** @brief The flux-law fixture's law, one set of expressions for the host
    MixedFluxFunction and the device callable: the dual flux
    `F = a(p, |u|) M(x) u + g(x, p)`, `a = 1 + p^2/2 + |u|^2/4`, M not
    symmetric and both M and g depending on x -- so a transposed block, a
    wrong point, a dropped |u| term or a dropped p term each move the answer.
    Writes F (2), and the derivatives when @a Jp (2, dF/dp) and @a Ju
    (2 x 2 column-major, dF_k/du_l) are not NULL. */
MFEM_HOST_DEVICE inline void FluxLawEval(const real_t *x, real_t p,
                                         const real_t *u, real_t *F,
                                         real_t *Jp, real_t *Ju)
{
   const real_t M[4] = {2.0, -0.1, 0.3 + 0.2 * x[0], 1.0 + 0.5 * x[1]};
   const real_t a = 1.0 + 0.5 * p * p + 0.25 * (u[0] * u[0] + u[1] * u[1]);
   const real_t Mu[2] = {M[0] * u[0] + M[2] * u[1], M[1] * u[0] + M[3] * u[1]};
   F[0] = a * Mu[0] + 0.3 * p + x[1];
   F[1] = a * Mu[1] - 0.2 + 0.4 * x[0] * p;
   if (Jp)
   {
      Jp[0] = p * Mu[0] + 0.3;
      Jp[1] = p * Mu[1] + 0.4 * x[0];
   }
   if (Ju)
   {
      for (int l = 0; l < 2; l++)
         for (int k = 0; k < 2; k++)
         { Ju[k + 2 * l] = a * M[k + 2 * l] + Mu[k] * 0.5 * u[l]; }
   }
}

/// FluxLawEval() as the MixedFluxFunction the element loop asks on the host.
class FluxLawFunction : public MixedFluxFunction
{
public:
   FluxLawFunction() : MixedFluxFunction(1, 2) { }

   real_t ComputeDualFlux(const Vector &state, const DenseMatrix &flux,
                          ElementTransformation &Tr,
                          DenseMatrix &dual) const override
   {
      Vector x;
      Tr.Transform(Tr.GetIntPoint(), x);
      const real_t u[2] = {flux(0, 0), flux(0, 1)};
      real_t F[2];
      FluxLawEval(x.GetData(), state(0), u, F, nullptr, nullptr);
      dual.SetSize(1, 2);
      dual(0, 0) = F[0];
      dual(0, 1) = F[1];
      return 1.0;
   }

   real_t ComputeFlux(const Vector &, ElementTransformation &,
                      DenseMatrix &flux) const override
   {
      flux = 0.0;
      return 0.0;
   }

   void ComputeDualFluxJacobian(const Vector &state, const DenseMatrix &flux,
                                ElementTransformation &Tr, DenseMatrix &J_u,
                                DenseMatrix &J_F) const override
   {
      Vector x;
      Tr.Transform(Tr.GetIntPoint(), x);
      const real_t u[2] = {flux(0, 0), flux(0, 1)};
      real_t F[2], Jp[2], Ju[4];
      FluxLawEval(x.GetData(), state(0), u, F, Jp, Ju);
      J_u.SetSize(2, 1);
      J_u(0, 0) = Jp[0];
      J_u(1, 0) = Jp[1];
      J_F.SetSize(2);
      for (int l = 0; l < 2; l++)
         for (int k = 0; k < 2; k++) { J_F(k, l) = Ju[k + 2 * l]; }
   }
};

/** @brief CallerRoute() for LocalOpType::FullNL: the flux law on the block
    nonlinear form (a MixedConductionNLFIntegrator of FluxLawFunction) beside
    the caller-integrand potential mass. The batched side is
    NPCFluxLawResidual() / NPCFluxLawGradient() with FluxLawEval() as the
    caller's device law; the reference is the element loop, which asks the
    integrator. @a lin_mass puts a linear flux mass beside the law (the
    route adds it); without, the law is the whole flux mass, meq's shape.
    @a factor_batched picks the batched side's LocalFactorMode, so the
    host factorisation reads the blocks the device wrote. @a perturb makes
    the CALLABLE differ from the host law -- 1: F scaled on the residual,
    2: dF/du scaled on the gradient -- for the controls that say the route,
    and not the element loop asking the same law, produced the answer. */
inline CallerRouteOutcome FluxLawRoute(int order, int steps, int ncols,
                                       bool tri, bool lin_mass,
                                       bool factor_batched, int perturb = 0)
{
   const real_t c = 0.35;
   struct Fx
   {
      std::unique_ptr<Mesh> mesh;
      std::unique_ptr<L2_FECollection> u_coll, p_coll;
      std::unique_ptr<DG_Interface_FECollection> t_coll;
      std::unique_ptr<FiniteElementSpace> Vh, Wh, Mh;
      std::unique_ptr<MixedSystemForm> mixed_system;
      ConstantCoefficient one{1.0}, half{0.5};
      FluxLawFunction law;
      MixedSystemHybridization *dh{nullptr};
      std::unique_ptr<BlockVector> x;
      Vector x_tr;
   };
   auto build = [&](Fx &F, bool batched)
   {
      const int dim = 2, n = 4;
      F.mesh.reset(new Mesh(Mesh::MakeCartesian2D(
                               n, n, tri ? Element::TRIANGLE
                               : Element::QUADRILATERAL, false, 0.8, 1.2)));
      F.u_coll.reset(new L2_FECollection(order, dim, BasisType::GaussLobatto));
      F.p_coll.reset(new L2_FECollection(order, dim));
      F.t_coll.reset(new DG_Interface_FECollection(order, dim));
      F.Vh.reset(new FiniteElementSpace(F.mesh.get(), F.u_coll.get(), dim));
      F.Wh.reset(new FiniteElementSpace(F.mesh.get(), F.p_coll.get()));
      F.Mh.reset(new FiniteElementSpace(F.mesh.get(), F.t_coll.get()));
      F.mixed_system.reset(new MixedSystemForm(F.Vh.get(), F.Wh.get()));
      F.mixed_system->GetFluxDivForm()->AddDomainIntegrator(
         new VectorDivergenceIntegrator());
      F.mixed_system->GetFluxDivForm()->AddBdrFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));
      F.mixed_system->GetBlockNonlinearForm()->AddDomainIntegrator(
         new MixedConductionNLFIntegrator(F.law));
      if (lin_mass)
      {
         F.mixed_system->GetFluxMassForm()->AddDomainIntegrator(
            new VectorMassIntegrator(F.half));
      }
      const IntegrationRule &ir =
         IntRules.Get(tri ? Geometry::TRIANGLE : Geometry::SQUARE, 2 * order + 3);
      F.mixed_system->GetPotentialMassNonlinearForm()->AddDomainIntegrator(
         new CallerCubicNLF(c, &ir));
      BilinearForm *M_p = F.mixed_system->GetPotentialMassForm();
      M_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(F.one, 1.0));
      M_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(F.one, 1.0));
      Array<int> ess_flux;
      F.mixed_system->EnableHybridization(F.Mh.get(), new NormalTraceJumpIntegrator(),
                                          ess_flux);
      F.dh = F.mixed_system->GetHybridization();
      F.dh->EnableNPC();
      if (batched && factor_batched)
      { F.dh->SetLocalFactorMode(MixedSystemHybridization::LocalFactorMode::Batched); }
      Array<int> all(F.mesh->bdr_attributes.Max());
      all = 1;
      F.dh->SetEssentialBC(all);
      F.mixed_system->Assemble();
      F.mixed_system->Finalize();
      F.x.reset(new BlockVector(F.mixed_system->GetOffsets()));
      for (int i = 0; i < F.x->Size(); i++)
      { (*F.x)(i) = 0.5 * std::sin(0.71 * i + 0.5) + 0.25 * std::cos(0.113 * i); }
      F.x_tr.SetSize(F.Mh->GetVSize());
      for (int i = 0; i < F.x_tr.Size(); i++)
      { F.x_tr(i) = std::sin(0.71 * i + 2.1) + 0.5 * std::cos(0.113 * i); }
   };
   Fx ref, bat;
   build(ref, false);
   build(bat, true);

   const Array<int> &doffs = ref.mixed_system->GetOffsets();
   const int nu = doffs[1], np = doffs[2] - doffs[1], nt = ref.x_tr.Size();
   Array<int> offs({0, nu, nu + np, nu + np + nt}), loc_offs({0, nu, nu + np});
   const int N = offs.Last();

   std::vector<Vector> X(ncols), Yr(ncols), Yb(ncols);
   Array<const Vector *> XP(ncols);
   Array<Vector *> YRP(ncols), YBP(ncols);
   for (int j = 0; j < ncols; j++)
   {
      X[j].SetSize(N);
      for (int i = 0; i < N; i++)
      { X[j](i) = std::sin(0.37 * i + 1.7 * j) + 0.25 * (j + 1) * std::cos(0.11 * i); }
      Yr[j].SetSize(N);
      Yb[j].SetSize(N);
      Yb[j].UseDevice(true);
      XP[j] = &X[j];
      YRP[j] = &Yr[j];
      YBP[j] = &Yb[j];
   }

   UMFPackSolver trace_ref, trace_bat;
   MixedSystemNPCSolver lin_ref(trace_ref), lin_bat(trace_bat);
   BlockVector b(doffs), r_ref(doffs), r_bat(doffs);
   b = 0.0;
   Vector rt_ref, rt_bat;

   auto law = [perturb] MFEM_HOST_DEVICE (const HDGFluxPoint &pt, real_t *F,
                                          real_t *Jp, real_t *Ju)
   {
      FluxLawEval(pt.x, pt.p, pt.u, F, Jp, Ju);
      if (perturb == 1 && !Jp) { F[0] *= 1.25; }
      if (perturb == 2 && Ju) { Ju[0] *= 1.25; }
   };

   CallerRouteOutcome out;
   out.took_residual = out.took_gradient = true;
   auto worst = [](const Vector &got, const Vector &want, real_t &w, real_t &s)
   {
      for (int i = 0; i < want.Size(); i++)
      {
         w = std::max(w, std::abs(got(i) - want(i)));
         s = std::max(s, std::abs(want(i)));
      }
   };
   for (int k = 0; k < steps; k++)
   {
      ref.dh->NPCResidual(b, *ref.x, ref.x_tr, r_ref, rt_ref);
      bat.dh->NPCFluxLawResidual(b, *bat.x, bat.x_tr, r_bat, rt_bat, law,
                                 [c] MFEM_HOST_DEVICE (int, int, real_t, real_t,
                                                       real_t u)
      { return CallerLaw(u, c); });
      out.took_residual = out.took_residual && bat.dh->CanBatchFluxLaw();

      Operator &S_ref = ref.dh->NPCGradient(*ref.x, ref.x_tr);
      Operator &S_bat =
         bat.dh->NPCFluxLawGradient(*bat.x, bat.x_tr, law,
                                    [c] MFEM_HOST_DEVICE (int, int, real_t,
                                                          real_t, real_t u)
      { return CallerDLaw(u, c); });
      out.took_gradient = out.took_gradient && bat.dh->CanBatchFluxLaw();

      MixedSystemNPCOperator::Jacobian J_ref(*ref.dh, S_ref, offs, loc_offs);
      MixedSystemNPCOperator::Jacobian J_bat(*bat.dh, S_bat, offs, loc_offs);
      lin_ref.SetOperator(J_ref);
      lin_bat.SetOperator(J_bat);
      for (int j = 0; j < ncols; j++) { Yb[j].Write(); }
      lin_ref.ArrayMult(XP, YRP);
      lin_bat.ArrayMult(XP, YBP);
      out.took_traversal = bat.dh->CanBatchNPCTraversal();

      r_ref.HostRead(); r_bat.HostRead(); rt_ref.HostRead(); rt_bat.HostRead();
      out.nonfinite += r_bat.CheckFinite() + rt_bat.CheckFinite();
      worst(r_bat, r_ref, out.worst_r, out.scale_r);
      worst(rt_bat, rt_ref, out.worst_r, out.scale_r);
      for (int j = 0; j < ncols; j++)
      {
         Yr[j].HostRead();
         Yb[j].HostRead();
         out.nonfinite += Yb[j].CheckFinite();
         worst(Yb[j], Yr[j], out.worst_y, out.scale_y);
      }

      *ref.x *= 1.1;
      *bat.x *= 1.1;
   }
   return out;
}

/** @brief A stabilization that depends on its ELEMENT's whole potential
    through one scalar per element, meq's per-element tau in a smooth form:

        s = s_diff + tau_K (1 + 0.2 u^2),   tau_K = kappa m_K^2,

    m_K the mean of element K's potential dofs. Smooth on purpose: the case
    built on it takes a finite difference, and a max() kink would put the
    difference across a branch. The weight ds/dtau_K = 1 + 0.2 u^2 varies over
    the points and ds/du = 0.4 tau_K u is not zero, so a kernel that dropped
    the per-point weight, or let one derivative replace the other, fails.
    The host Eval() reads tau_K from @a tK by the element transformation's
    number, which is what the element loop's residual is checked by. */
class ElemTauStab : public HDGStabilization
{
public:
   bool IsConstant() const override { return false; }
   bool EvaluatedByCaller() const override { return true; }
   real_t Eval(real_t s, real_t, real_t u, real_t,
               ElementTransformation &Tr) const override
   { return s + tK[Tr.ElementNo] * (1.0 + 0.2 * u * u); }
   void EvalGrad(real_t, real_t, real_t u, real_t,
                 ElementTransformation &Tr, real_t &d1s,
                 real_t &d2s) const override
   {
      d1s = 0.4 * tK[Tr.ElementNo] * u;
      d2s = 0.0;
   }
   const real_t *tK{nullptr};   ///< host, (NE)
};

/// ElemTauStab as the caller's device callable, reading tau_K by element.
struct ElemTauCallable
{
   const real_t *tK;   ///< device, (NE)
   MFEM_HOST_DEVICE real_t operator()(const HDGFacePoint &pt, real_t *d1s,
                                      real_t *d2s) const
   {
      const real_t t = tK[pt.element];
      if (d1s) { *d1s = 0.4 * t * pt.u; *d2s = 0.0; }
      return pt.s_diff + t * (1.0 + 0.2 * pt.u * pt.u);
   }
};

/// ElemTauStab's ds/dtau_K at the point.
struct ElemTauWeight
{
   MFEM_HOST_DEVICE real_t operator()(const HDGFacePoint &pt, real_t *,
                                      real_t *) const
   { return 1.0 + 0.2 * pt.u * pt.u; }
};

/// tau_K = kappa m_K^2 and its gradient 2 kappa m_K / nd, from @a p.
inline void ElemTauTables(const FiniteElementSpace &Wh, const Vector &p,
                          real_t kappa, Vector &tK, Vector &grad)
{
   const int NE = Wh.GetNE(), nd = Wh.GetFE(0)->GetDof();
   tK.SetSize(NE);
   grad.SetSize(nd * NE);
   tK.UseDevice(true);
   grad.UseDevice(true);
   const real_t *pp = p.HostRead();
   real_t *t = tK.HostWrite();
   real_t *g = grad.HostWrite();
   Array<int> dofs;
   for (int e = 0; e < NE; e++)
   {
      Wh.GetElementDofs(e, dofs);
      real_t m = 0.0;
      for (int j = 0; j < nd; j++) { m += pp[dofs[j]]; }
      m /= nd;
      t[e] = kappa * m * m;
      for (int j = 0; j < nd; j++) { g[j + nd * e] = 2.0 * kappa * m / nd; }
   }
}

/// What the element stabilization's gradient gave.
struct ElemTauOutcome
{
   bool took_res{}, took_grad{}, took_face{};
   real_t worst_r{}, scale_r{};   ///< seam residual against the element loop
   real_t solve_res{};            ///< |S dtr - b_tr| / |b_tr|
   real_t err_with{}, err_without{};   ///< |FD(dx) + r| / |r|
   real_t worst_list{};           ///< the list overload against this one
   real_t scale_g{};              ///< |g_K| at the state
   int nonfinite{};
};

/** @brief The per-element stabilization's Jacobian through
    NPCGradient(..., tau, dtau, tau_grad), by what Newton needs of it: the
    step it gives, recovered from the reduced solve, must satisfy J dx = -r,
    so the central difference of the RESIDUAL along that step gives back -r.
    That checks D, G and the reduction together, against a residual computed
    with no derivative at all. The same step from the overload without the
    element share is the control: it must MISS by a margin, or the share did
    not matter at this state.

    The residual with the element's tau through the plain callable is also
    compared with the element loop asking ElemTauStab::Eval() -- that the
    seam already carries the VALUE of a per-element tau was meq's question.
    And the overload with an (empty) element list must give the same reduced
    operator to the bit. */
inline ElemTauOutcome ElemTau(int order, Element::Type etype,
                              bool batched_factor)
{
   const real_t c = 0.35, kappa = 2.0;
   ElemTauStab sr, ss;
   TauHDG R(4, order, etype, sr, c), S(4, order, etype, ss, c);
   Vector x_tr0, x_tr0s;
   BlockVector b, bs;
   TauSetup(R, x_tr0, b, false);
   TauSetup(S, x_tr0s, bs, batched_factor);
   MixedSystemHybridization *dr = R.mixed_system.GetHybridization();
   MixedSystemHybridization *ds = S.mixed_system.GetHybridization();
   auto f = [c] MFEM_HOST_DEVICE (int, int, real_t, real_t, real_t u)
   { return CallerLaw(u, c); };
   auto g = [c] MFEM_HOST_DEVICE (int, int, real_t, real_t, real_t u)
   { return CallerDLaw(u, c); };

   ElemTauOutcome out;
   BlockVector x(S.mixed_system.GetOffsets());
   for (int i = 0; i < x.Size(); i++)
   { x(i) = 1.0 + 0.5 * std::sin(0.71 * i + 0.5) + 0.3 * std::cos(0.113 * i); }
   Vector x_tr(x_tr0s);
   for (int i = 0; i < x_tr.Size(); i++)
   { x_tr(i) += 1.0 + 0.4 * std::sin(0.37 * i + 2.1); }

   // The seam's residual at a state, tau_K taken from that state.
   auto residual = [&](const BlockVector &xs, const Vector &xts,
                       BlockVector &r, Vector &r_tr)
   {
      Vector tK, grad;
      ElemTauTables(S.Wh, xs.GetBlock(1), kappa, tK, grad);
      ds->NPCResidual(bs, xs, xts, r, r_tr, f, ElemTauCallable{tK.Read()});
      r.HostRead();
      r_tr.HostRead();
   };

   BlockVector r(S.mixed_system.GetOffsets());
   Vector r_tr;
   {
      // The element loop first: its host tau_K pointer is taken before any
      // device read of the table (the debug device re-protects host pages).
      Vector tK, grad;
      ElemTauTables(R.Wh, x.GetBlock(1), kappa, tK, grad);
      sr.tK = tK.HostRead();
      BlockVector rr(R.mixed_system.GetOffsets());
      Vector rtr;
      dr->NPCResidual(b, x, x_tr, rr, rtr);
      residual(x, x_tr, r, r_tr);
      out.took_res = ds->CanBatchNonlinearResidual(true);
      out.took_face = ds->CanBatchFaceStabilization();
      // Through HostRead() pointers: under Device("debug") a raw v(i) after
      // a device read of v faults even with the host copy valid.
      const real_t *pr = rr.HostRead(), *prt = rtr.HostRead();
      const real_t *ps = r.HostRead(), *pst = r_tr.HostRead();
      for (int i = 0; i < rr.Size(); i++)
      {
         out.worst_r = std::max(out.worst_r, std::abs(ps[i] - pr[i]));
         out.scale_r = std::max(out.scale_r, std::abs(pr[i]));
      }
      for (int i = 0; i < rtr.Size(); i++)
      {
         out.worst_r = std::max(out.worst_r, std::abs(pst[i] - prt[i]));
         out.scale_r = std::max(out.scale_r, std::abs(prt[i]));
      }
      out.nonfinite += r.CheckFinite() + r_tr.CheckFinite();
   }

   Vector tK, grad;
   ElemTauTables(S.Wh, x.GetBlock(1), kappa, tK, grad);
   out.scale_g = grad.Normlinf();
   const ElemTauCallable tau{tK.Read()};
   const ElemTauWeight dtau;

   // The Newton step from one gradient, and how far the residual's
   // central difference along it is from -r.
   auto step_error = [&](bool with_share, real_t *solve_res)
   {
      Operator &Sg = with_share
                     ? ds->NPCGradient(x, x_tr, g, tau, dtau, grad)
                     : ds->NPCGradient(x, x_tr, g, tau);
      if (with_share) { out.took_grad = ds->CanBatchNonlinearGradient(true); }
      Vector b_tr, dtr;
      ds->NPCReduce(r, r_tr, b_tr);
      UMFPackSolver umf;
      umf.SetOperator(Sg);
      dtr.SetSize(b_tr.Size());
      dtr = 0.0;
      umf.Mult(b_tr, dtr);
      Vector chk(b_tr.Size());
      Sg.Mult(dtr, chk);
      chk -= b_tr;
      if (solve_res)
      { *solve_res = chk.Normlinf() / std::max(b_tr.Normlinf(), real_t(1e-300)); }
      BlockVector dx(S.mixed_system.GetOffsets());
      ds->NPCRecover(r, dtr, dx);
      out.nonfinite += dx.CheckFinite() + dtr.CheckFinite();
      const real_t eps = 1e-5 / std::max(std::max(dx.Normlinf(),
                                                  dtr.Normlinf()),
                                         real_t(1e-300));
      BlockVector xp(S.mixed_system.GetOffsets()), xm(S.mixed_system.GetOffsets()),
                  rp(S.mixed_system.GetOffsets()), rm(S.mixed_system.GetOffsets());
      Vector xtp(x_tr.Size()), xtm(x_tr.Size()), rtp, rtm;
      {
         const real_t *px = x.HostRead(), *pd = dx.HostRead();
         real_t *pp = xp.HostWrite(), *pm = xm.HostWrite();
         for (int i = 0; i < x.Size(); i++)
         {
            pp[i] = px[i] + eps * pd[i];
            pm[i] = px[i] - eps * pd[i];
         }
         const real_t *pt = x_tr.HostRead(), *pdt = dtr.HostRead();
         real_t *ptp = xtp.HostWrite(), *ptm = xtm.HostWrite();
         for (int i = 0; i < x_tr.Size(); i++)
         {
            ptp[i] = pt[i] + eps * pdt[i];
            ptm[i] = pt[i] - eps * pdt[i];
         }
      }
      xp.SyncToBlocks();
      xm.SyncToBlocks();
      residual(xp, xtp, rp, rtp);
      residual(xm, xtm, rm, rtm);
      // The state is the hybridization's: put it back at x for what follows.
      BlockVector r0(S.mixed_system.GetOffsets());
      Vector rt0;
      residual(x, x_tr, r0, rt0);
      real_t worst = 0.0, scale = 0.0;
      const real_t *pr = r.HostRead(), *prt = r_tr.HostRead();
      const real_t *pp = rp.HostRead(), *pm = rm.HostRead();
      const real_t *ptp = rtp.HostRead(), *ptm = rtm.HostRead();
      for (int i = 0; i < r.Size(); i++)
      {
         worst = std::max(worst, std::abs((pp[i] - pm[i]) / (2 * eps) + pr[i]));
         scale = std::max(scale, std::abs(pr[i]));
      }
      for (int i = 0; i < r_tr.Size(); i++)
      {
         worst = std::max(worst,
                          std::abs((ptp[i] - ptm[i]) / (2 * eps) + prt[i]));
         scale = std::max(scale, std::abs(prt[i]));
      }
      return worst / std::max(scale, real_t(1e-300));
   };
   out.err_with = step_error(true, &out.solve_res);
   out.err_without = step_error(false, nullptr);

   // The list overload, with no element listed, against the one without.
   {
      Vector v, Sv1, Sv2;
      Operator &S1 = ds->NPCGradient(x, x_tr, g, tau, dtau, grad);
      v.SetSize(S1.Width());
      for (int i = 0; i < v.Size(); i++) { v(i) = std::cos(0.53 * i + 0.2); }
      Sv1.SetSize(S1.Height());
      S1.Mult(v, Sv1);
      Vector keep(Sv1.Size());
      {
         const real_t *p1 = Sv1.HostRead();
         real_t *pk = keep.HostWrite();
         for (int i = 0; i < keep.Size(); i++) { pk[i] = p1[i]; }
      }
      Array<int> none;
      Vector no_blocks;
      Operator &S2 = ds->NPCGradient(x, x_tr, g, tau, dtau, grad, none,
                                     no_blocks);
      Sv2.SetSize(S2.Height());
      S2.Mult(v, Sv2);
      const real_t *p2 = Sv2.HostRead(), *pk = keep.HostRead();
      for (int i = 0; i < keep.Size(); i++)
      { out.worst_list = std::max(out.worst_list, std::abs(p2[i] - pk[i])); }
   }
   return out;
}

/** @brief A smooth state-dependent stabilization for the reconstruction's
    tangent, `s = s_diff (1 + c u^2 + c2 uhat^2 + k P)`, P a parameter that
    moves tau with no du -- meq's labels in miniature.

    Frozen (@a frozen set) it reads the potential from that grid function at
    the transformation's point and says IsConstant(), as meq's per-element
    freeze does; the per-element route cannot read the trace there, so a
    frozen one needs c2 = 0. Live, it is the seam's stabilization and its
    host Eval() is what Reconstruct()'s host total flux asks at the state. */
class TangentStab : public HDGStabilization
{
public:
   TangentStab(real_t c_, real_t c2_, real_t k_) : c(c_), c2(c2_), k(k_) { }
   bool IsConstant() const override { return frozen != nullptr; }
   bool EvaluatedByCaller() const override { return true; }
   real_t Eval(real_t s, real_t, real_t u, real_t uhat,
               ElementTransformation &T) const override
   {
      if (frozen)
      {
         MFEM_VERIFY(c2 == 0.0, "a frozen TangentStab cannot read the trace");
         u = frozen->GetValue(T, T.GetIntPoint());
      }
      return s * (1.0 + c * u * u + c2 * uhat * uhat + k * P);
   }
   void EvalGrad(real_t s, real_t, real_t u, real_t uhat,
                 ElementTransformation &, real_t &d1s,
                 real_t &d2s) const override
   {
      if (frozen) { d1s = 0.0; d2s = 0.0; return; }
      d1s = s * 2.0 * c * u;
      d2s = s * 2.0 * c2 * uhat;
   }
   real_t c, c2, k, P{0.0};
   const GridFunction *frozen{nullptr};
};

/** @brief TangentStab's derivative along one direction, for the
    per-element route: `s_diff (2 c u0 du + k dP)`, u0 and du read from the
    state's and the direction's potentials at the point. */
class TangentDStab : public HDGStabilization
{
public:
   bool IsConstant() const override { return true; }
   real_t Eval(real_t s, real_t, real_t, real_t,
               ElementTransformation &T) const override
   {
      const real_t u0 = state->GetValue(T, T.GetIntPoint());
      const real_t du = dir->GetValue(T, T.GetIntPoint());
      return s * (2.0 * c * u0 * du + k * dP);
   }
   void EvalGrad(real_t, real_t, real_t, real_t, ElementTransformation &,
                 real_t &d1s, real_t &d2s) const override
   { d1s = 0.0; d2s = 0.0; }
   const GridFunction *state{nullptr}, *dir{nullptr};
   real_t c{0.0}, k{0.0}, dP{0.0};
};

/// TangentStab as the seam's callable; @a grad false reports no derivative.
struct TangentTau
{
   real_t c, c2, k, P;
   bool grad;
   MFEM_HOST_DEVICE real_t operator()(const HDGFacePoint &pt, real_t *d1s,
                                      real_t *d2s) const
   {
      const real_t s = pt.s_diff, u = pt.u, uh = pt.uhat;
      if (d1s)
      {
         *d1s = grad ? s * 2.0 * c * u : 0.0;
         *d2s = grad ? s * 2.0 * c2 * uh : 0.0;
      }
      return s * (1.0 + c * u * u + c2 * uh * uh + k * P);
   }
};

/// The parameter's share of dtau, per direction.
struct TangentExtra
{
   real_t k;
   real_t dP[4];
   MFEM_HOST_DEVICE real_t operator()(const HDGFacePoint &pt, int dir) const
   { return pt.s_diff * k * dP[dir]; }
};

/// What the reconstruction's tangent gave against its references.
struct TangentOutcome
{
   bool took{};                       ///< the batched route ran (batched arm)
   std::vector<real_t> err_fd;        ///< per direction, best rung
   std::vector<real_t> spread;        ///< per direction, ladder spread
   std::vector<real_t> err_ctrl;      ///< the frozen-tau map against the FD
   real_t err_state{}, scale_state{}; ///< state's outputs against Reconstruct()
   real_t zero_worst{};               ///< dtau = 0 against Reconstruct(dir)
   real_t zero_scale{};
   int nonfinite{};
};

/** @brief MixedSystemForm::ReconstructTangent() on TauHDG at a synthetic state,
    two directions in one call: a random direction of (u, p, trace) with the
    parameter moved too, and the parameter alone. Each direction's tangent
    is compared, over all four outputs (ut, u*, p*, tr*), with the central
    difference of Reconstruct() frozen at each perturbed state -- meq's
    acceptance -- on a ladder of steps, and the frozen-tau map (the same
    call with dtau zero) is the control that must miss.

    @a batched takes the batched route through the callables, else the
    per-element one through TangentDStab. @a c2 (batched only) makes tau
    depend on the trace. @a refine is SetLocalRefinement(). Also returned:
    the state's own outputs against Reconstruct() of the state, and the
    tangent with dtau zero against Reconstruct() of the direction (to the bit
    on the per-element route), where @a c2 is zero -- zero_scale is -1
    otherwise. */
inline TangentOutcome Tangent(int order, Element::Type etype, bool batched,
                              real_t c2, bool refine)
{
   using AM = MixedSystemHybridization::AssemblyMode;
   const real_t c = 0.5, k = 0.8, P0 = 0.3, ccub = 0.35;
   TangentStab st(c, c2, k);
   st.P = P0;
   TauHDG F(4, order, etype, st, ccub);
   Vector x_tr0;
   BlockVector b;
   TauSetup(F, x_tr0, b, false);
   MixedSystemHybridization *dh = F.mixed_system.GetHybridization();
   dh->SetLocalRefinement(refine);
   dh->SetAssemblyMode(batched ? AM::Batched : AM::Serial);
   const Array<int> &offs = F.mixed_system.GetOffsets();

   // The state, and two directions; the second moves the parameter alone.
   BlockVector x(offs);
   for (int i = 0; i < x.Size(); i++)
   { x(i) = 1.0 + 0.5 * std::sin(0.71 * i + 0.5) + 0.3 * std::cos(0.113 * i); }
   Vector x_tr(x_tr0);
   for (int i = 0; i < x_tr.Size(); i++)
   { x_tr(i) += 1.0 + 0.4 * std::sin(0.37 * i + 2.1); }
   const int D = 2;
   std::vector<BlockVector> dx(D, BlockVector(offs));
   std::vector<Vector> dtr(D, Vector(x_tr.Size()));
   const real_t dP[2] = {0.6, 1.0};
   for (int i = 0; i < x.Size(); i++)
   {
      dx[0](i) = 0.7 * std::cos(0.43 * i + 0.3);
      dx[1](i) = 0.0;
   }
   for (int i = 0; i < x_tr.Size(); i++)
   {
      dtr[0](i) = 0.5 * std::sin(0.29 * i + 1.1);
      dtr[1](i) = 0.0;
   }
   for (int i = 0; i < D; i++) { dx[i].SyncToBlocks(); }

   TangentOutcome out;
   // The four outputs laid end to end, on the host.
   auto cat = [](GridFunction &a, GridFunction &b, GridFunction &cc,
                 GridFunction &d)
   {
      std::vector<real_t> v;
      for (GridFunction *g : {&a, &b, &cc, &d})
      {
         const real_t *pg = g->HostRead();
         v.insert(v.end(), pg, pg + g->Size());
      }
      return v;
   };
   auto maxabs = [](const std::vector<real_t> &v)
   {
      real_t m = 0.0;
      for (real_t e : v) { m = std::max(m, std::abs(e)); }
      return m;
   };

   // Reconstruct() at (xs, xts, P), tau frozen there, into @a o.
   GridFunction ph(&F.Wh);
   GridFunction r_ut, r_u, r_p, r_tr;
   auto rec = [&](const BlockVector &xs, const Vector &xts, real_t P)
   {
      st.P = P;
      if (batched)
      {
         st.frozen = nullptr;
         MFEM_VERIFY(dh->FreezeFaceStabilization(xs.GetBlock(1), xts,
                                                 TangentTau{c, c2, k, P, true}),
                     "the fixture's seam declined");
      }
      else
      {
         ph = xs.GetBlock(1);
         st.frozen = &ph;
      }
      F.mixed_system.Reconstruct(xs, xts, r_ut, r_u, r_p, r_tr);
      return cat(r_ut, r_u, r_p, r_tr);
   };

   // ---- The tangent, and the frozen-tau control.
   GridFunction ut, u, p, tr;
   std::vector<GridFunction> gut(2 * D), gu(2 * D), gp(2 * D), gtr(2 * D);
   std::vector<std::unique_ptr<GridFunction>> pdir(D);
   for (int i = 0; i < D; i++) { pdir[i].reset(new GridFunction(&F.Wh)); }
   GridFunction pstate(&F.Wh);
   pstate = x.GetBlock(1);
   std::vector<TangentDStab> ds(D);
   auto run = [&](bool with_tau, int base)
   {
      std::vector<MixedSystemTangentDirection> dirs(D);
      for (int i = 0; i < D; i++)
      {
         dirs[i].dsol = &dx[i];
         dirs[i].dsol_r = &dtr[i];
         dirs[i].dut = &gut[base + i];
         dirs[i].du = &gu[base + i];
         dirs[i].dp = &gp[base + i];
         dirs[i].dtr = &gtr[base + i];
      }
      st.P = P0;
      if (batched)
      {
         st.frozen = nullptr;
         TangentExtra ex{k, {0.0, 0.0, 0.0, 0.0}};
         for (int i = 0; i < D && with_tau; i++) { ex.dP[i] = dP[i]; }
         out.took = F.mixed_system.ReconstructTangent(x, x_tr, ut, u, p, tr, dirs,
                                                      TangentTau{c, c2, k, P0, with_tau},
                                                      ex);
      }
      else
      {
         ph = x.GetBlock(1);
         st.frozen = &ph;
         for (int i = 0; i < D && with_tau; i++)
         {
            *pdir[i] = dx[i].GetBlock(1);
            ds[i].state = &pstate;
            ds[i].dir = pdir[i].get();
            ds[i].c = c;
            ds[i].k = k;
            ds[i].dP = dP[i];
            dirs[i].dtau = &ds[i];
         }
         F.mixed_system.ReconstructTangent(x, x_tr, ut, u, p, tr, dirs);
      }
   };
   run(true, 0);
   const std::vector<real_t> state_t = cat(ut, u, p, tr);
   run(false, D);

   // ---- The state's own outputs against Reconstruct() of the state.
   {
      const std::vector<real_t> s0 = rec(x, x_tr, P0);
      for (size_t j = 0; j < s0.size(); j++)
      {
         out.err_state = std::max(out.err_state, std::abs(state_t[j] - s0[j]));
      }
      out.scale_state = maxabs(s0);
   }

   // ---- Each direction against the central difference, on a ladder.
   // The difference at step h, through host pointers (a raw v(i) after a
   // device read faults under Device("debug")).
   auto fdiff = [&](int i, real_t h)
   {
      BlockVector xp(offs), xm(offs);
      Vector xtp(x_tr.Size()), xtm(x_tr.Size());
      {
         const real_t *px = x.HostRead(), *pd = dx[i].HostRead();
         real_t *pp = xp.HostWrite(), *pm = xm.HostWrite();
         for (int j = 0; j < x.Size(); j++)
         {
            pp[j] = px[j] + h * pd[j];
            pm[j] = px[j] - h * pd[j];
         }
         const real_t *pt = x_tr.HostRead(), *pdt = dtr[i].HostRead();
         real_t *ptp = xtp.HostWrite(), *ptm = xtm.HostWrite();
         for (int j = 0; j < x_tr.Size(); j++)
         {
            ptp[j] = pt[j] + h * pdt[j];
            ptm[j] = pt[j] - h * pdt[j];
         }
      }
      xp.SyncToBlocks();
      xm.SyncToBlocks();
      const std::vector<real_t> rp = rec(xp, xtp, P0 + h * dP[i]);
      const std::vector<real_t> rm = rec(xm, xtm, P0 - h * dP[i]);
      std::vector<real_t> fd(rp.size());
      for (size_t j = 0; j < fd.size(); j++) { fd[j] = (rp[j] - rm[j]) / (2 * h); }
      return fd;
   };
   const real_t hs[3] = {1e-2, 1e-3, 1e-4};
   for (int i = 0; i < D; i++)
   {
      const std::vector<real_t> t = cat(gut[i], gu[i], gp[i], gtr[i]);
      const std::vector<real_t> t0 = cat(gut[D + i], gu[D + i], gp[D + i],
                                         gtr[D + i]);
      for (real_t e : t) { if (!std::isfinite(e)) { out.nonfinite++; } }
      real_t best = 1e300, ctrl = 1e300;
      std::vector<std::vector<real_t>> fds;
      for (real_t h : hs)
      {
         fds.push_back(fdiff(i, h));
         const std::vector<real_t> &fd = fds.back();
         const real_t sc = std::max(maxabs(fd), real_t(1e-300));
         real_t e = 0.0, ec = 0.0;
         for (size_t j = 0; j < fd.size(); j++)
         {
            e = std::max(e, std::abs(t[j] - fd[j]));
            ec = std::max(ec, std::abs(t0[j] - fd[j]));
         }
         best = std::min(best, e / sc);
         ctrl = std::min(ctrl, ec / sc);
      }
      out.err_fd.push_back(best);
      out.err_ctrl.push_back(ctrl);
      // The ladder's own spread: its two finest rungs against each other.
      real_t sp = 0.0;
      for (size_t j = 0; j < fds[1].size(); j++)
      { sp = std::max(sp, std::abs(fds[1][j] - fds[2][j])); }
      out.spread.push_back(sp / std::max(maxabs(fds[2]), real_t(1e-300)));
   }

   // ---- dtau = 0 against Reconstruct() of the direction, tau at the state.
   // Reconstruct()'s total flux on the batched route is the host loop, which
   // asks the integrator's stabilization: frozen at the state only through
   // the host freeze, which cannot read the trace. So with c2 = 0 alone.
   out.zero_scale = -1.0;
   if (c2 == 0.0)
   {
      st.P = P0;
      ph = x.GetBlock(1);
      st.frozen = &ph;
      if (batched)
      {
         MFEM_VERIFY(dh->FreezeFaceStabilization(x.GetBlock(1), x_tr,
                                                 TangentTau{c, c2, k, P0, true}),
                     "the fixture's seam declined");
      }
      F.mixed_system.Reconstruct(dx[0], dtr[0], r_ut, r_u, r_p, r_tr);
      const std::vector<real_t> r0 = cat(r_ut, r_u, r_p, r_tr);
      const std::vector<real_t> t0 = cat(gut[D], gu[D], gp[D], gtr[D]);
      for (size_t j = 0; j < r0.size(); j++)
      {
         out.zero_worst = std::max(out.zero_worst, std::abs(t0[j] - r0[j]));
      }
      out.zero_scale = maxabs(r0);
   }
   return out;
}

} // namespace mixed_system_plain_npc

#endif // MFEM_UNIT_FEM_MIXED_SYSTEM_PLAIN_NPC_HPP

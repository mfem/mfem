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

#include "mfem.hpp"
#include "unit_tests.hpp"

using namespace mfem;

namespace mixed_system_hybridization
{

// The mixed Darcy problem of examples/hdg/ex5.cpp,
//
//    k u + grad p = f
//      - div u    = g
//
// with the natural boundary condition -p = <given pressure>, k = 1, and the
// exact solution below -- for which f vanishes identically.

real_t pExact(const Vector &x)
{
   const real_t z = (x.Size() == 3) ? x(2) : 0.0;
   return exp(x(0)) * sin(x(1)) * cos(z);
}

void uExact(const Vector &x, Vector &u)
{
   const real_t z = (x.Size() == 3) ? x(2) : 0.0;
   u(0) = -exp(x(0)) * sin(x(1)) * cos(z);
   u(1) = -exp(x(0)) * cos(x(1)) * cos(z);
   if (x.Size() == 3) { u(2) = exp(x(0)) * sin(x(1)) * sin(z); }
}

// g = -div u = laplace p, which is -p in 3D and zero in 2D.
real_t gExact(const Vector &x)
{
   return (x.Size() == 3) ? -pExact(x) : 0.0;
}

real_t pNatural(const Vector &x) { return -pExact(x); }

/** A flux-mass boundary face integrator whose only property is that it is
    symmetric positive definite on the block of the element adjacent to the
    face: @a s times the identity. It discretises nothing. What is under test
    is the plumbing -- that the block reaches the element it belongs to, and
    that it is *added* to what the domain integrators have already put there
    rather than replacing it. */
class ScaledIdentityFaceIntegrator : public BilinearFormIntegrator
{
   const real_t s;
   const int vdim;

public:
   ScaledIdentityFaceIntegrator(real_t s_, int vdim_) : s(s_), vdim(vdim_) { }

   void AssembleFaceMatrix(const FiniteElement &el1, const FiniteElement &el2,
                           FaceElementTransformations &Trans,
                           DenseMatrix &elmat) override
   {
      const int n = el1.GetDof() * vdim;
      elmat.SetSize(n);
      elmat = 0.0;
      for (int i = 0; i < n; i++) { elmat(i, i) = s; }
   }
};

/// Which discretisation of the flux. DG is the Nguyen-Peraire-Cockburn
/// setting -- both variables discontinuous, coupled only through the trace and
/// a stabilisation tau. RT is the hybridized mixed method, kept as a control
/// because hybridization of it is algebraically exact and carries no tau at
/// all, which makes it a reference with nothing to tune.
enum class Form { RT, DG };

struct Result
{
   Vector u, p;         ///< the recovered flux and potential
   Vector t;            ///< the trace, as solved for (empty if not hybridized)
   real_t err_u, err_p; ///< L2 errors against the exact solution
   int    solved_size;  ///< size of the system actually solved
};

/// Solve the problem above with RT fluxes and L2 potentials, either as the
/// full block system or hybridized down to the traces. Everything except the
/// call to EnableHybridization() is shared, so a difference between the two
/// results is a property of the hybridization and of nothing else.
/** @a m_u_bdr installs one flux-mass boundary face integrator per entry, of
    the given scale. Empty for every caller but the boundary-face assembly
    test below. */
/** @a trace_order is the degree of the trace space; negative means @a order,
    which is what every caller but the redundant-trace test below wants. */
Result Solve(Mesh &mesh, int order, bool hybridize, Form form = Form::RT,
             real_t td = 0.5, const std::vector<real_t> &m_u_bdr = {},
             bool ess_trace = false, real_t marker_scale = -2.0,
             int trace_order = -1)
{
   const int dim = mesh.Dimension();

   std::unique_ptr<FiniteElementCollection> u_coll;
   if (form == Form::DG)
   {
      u_coll.reset(new L2_FECollection(order, dim, BasisType::GaussLobatto));
   }
   else
   {
      u_coll.reset(new RT_FECollection(order, dim));
   }
   L2_FECollection p_coll(order, dim);
   FiniteElementSpace fes_u(&mesh, u_coll.get(),
                            (form == Form::DG) ? dim : 1);
   FiniteElementSpace fes_p(&mesh, &p_coll);

   ConstantCoefficient k(1.0);
   VectorFunctionCoefficient fcoeff(dim, [](const Vector &, Vector &f)
   {
      f = 0.0;
   });
   FunctionCoefficient gcoeff(gExact);
   FunctionCoefficient natcoeff(pNatural);
   FunctionCoefficient pcoeff(pExact);
   VectorFunctionCoefficient ucoeff(dim, uExact);

   RatioCoefficient ik(1.0, k);

   MixedSystemForm mixed_system(&fes_u, &fes_p);

   LinearForm *fform = mixed_system.GetFluxRHS();
   if (form == Form::DG)
   {
      // Both variables discontinuous. The normal trace term on the divergence
      // form and the stabilisation on the potential mass form are what replace
      // the H(div) conformity that RT supplies for free.
      mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                             k));
      MixedBilinearForm *B = mixed_system.GetFluxDivForm();
      B->AddDomainIntegrator(new VectorDivergenceIntegrator());
      B->AddInteriorFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-1.)));
      mixed_system.GetPotentialMassForm()->AddInteriorFaceIntegrator(
         new HDGDiffusionIntegrator(ik, td));

      fform->AddDomainIntegrator(new VectorDomainLFIntegrator(fcoeff));
      fform->AddBdrFaceIntegrator(new VectorBoundaryFluxLFIntegrator(natcoeff));
   }
   else
   {
      mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorFEMassIntegrator(
                                                             k));
      mixed_system.GetFluxDivForm()->AddDomainIntegrator(
         new VectorFEDivergenceIntegrator);

      fform->AddDomainIntegrator(new VectorFEDomainLFIntegrator(fcoeff));
      if (!ess_trace)
      {
         fform->AddBoundaryIntegrator(
            new VectorFEBoundaryFluxLFIntegrator(natcoeff));
      }
      else
      {
         // The boundary block of C is registered from the divergence form's
         // boundary face *markers*: MixedSystemForm::Assemble() reads
         // B->GetBFBFI_Marker() and installs constr_flux_integ on each marker
         // it finds. The integrator object itself is never assembled on the
         // hybridized path -- only AssembleDivLDGFaces(), which the reduction
         // branch calls, touches it -- so what this line supplies is the
         // marker and nothing else.
         Array<int> all(mesh.bdr_attributes.Max());
         all = 1;
         mixed_system.GetFluxDivForm()->AddBdrFaceIntegrator(
            new TransposeIntegrator(new DGNormalTraceIntegrator(marker_scale)),
            all);
      }
   }
   mixed_system.GetPotentialRHS()->AddDomainIntegrator(new DomainLFIntegrator(
                                                          gcoeff));

   for (real_t s : m_u_bdr)
   {
      mixed_system.GetFluxMassForm()->AddBdrFaceIntegrator(
         new ScaledIdentityFaceIntegrator(s, fes_u.GetVDim()));
   }

   // The pressure enters naturally, so none of the flux dofs are essential.
   Array<int> ess_flux_tdofs;

   // The trace space is only built when it is used, but it must outlive the
   // MixedSystemForm's hybridization, hence the scope of these two.
   DG_Interface_FECollection trace_coll((trace_order < 0) ? order : trace_order,
                                        dim);
   FiniteElementSpace fes_t(&mesh, &trace_coll);
   Array<int> bdr_all(mesh.bdr_attributes.Max());
   bdr_all = 1;
   if (hybridize)
   {
      mixed_system.EnableHybridization(&fes_t, new NormalTraceJumpIntegrator(),
                                       ess_flux_tdofs);
      if (ess_trace) { mixed_system.GetHybridization()->SetEssentialBC(bdr_all); }
   }

   mixed_system.Assemble();

   BlockVector x(mixed_system.GetOffsets());
   x = 0.0;

   OperatorPtr A;
   Vector X, B;
   if (ess_trace)
   {
      GridFunction tr0(&fes_t);
      tr0 = 0.0;
      tr0.ProjectBdrCoefficient(pcoeff, bdr_all);
      X = tr0;
   }
   mixed_system.FormLinearSystem(ess_flux_tdofs, x, A, X, B, true);

   Result res;
   res.solved_size = X.Size();

   if (hybridize)
   {
      GSSmoother prec;
      GMRESSolver solver;
      solver.SetKDim(1000);
      solver.SetMaxIter(2000);
      solver.SetRelTol(0.0);
      solver.SetAbsTol(1e-14);
      solver.SetPreconditioner(prec);
      solver.SetOperator(*A);
      solver.Mult(B, X);
      REQUIRE(solver.GetConverged());
   }
   else
   {
      // Symmetric indefinite saddle-point system; the meshes here are small
      // enough that unpreconditioned MINRES is both adequate and boring.
      MINRESSolver solver;
      solver.SetMaxIter(20000);
      solver.SetRelTol(0.0);
      solver.SetAbsTol(1e-14);
      solver.SetOperator(*A);
      solver.Mult(B, X);
      REQUIRE(solver.GetConverged());
   }

   if (hybridize) { res.t = X; }

   mixed_system.RecoverFEMSolution(X, x);

   GridFunction u_h(&fes_u, x.GetBlock(0));
   GridFunction p_h(&fes_p, x.GetBlock(1));

   const int quad_order = 2 * order + 3;
   const IntegrationRule *irs[Geometry::NumGeom];
   for (int i = 0; i < Geometry::NumGeom; i++)
   {
      irs[i] = &(IntRules.Get(i, quad_order));
   }

   res.err_u = u_h.ComputeL2Error(ucoeff, irs);
   res.err_p = p_h.ComputeL2Error(pcoeff, irs);
   res.u = x.GetBlock(0);
   res.p = x.GetBlock(1);
   return res;
}

} // namespace mixed_system_hybridization

TEST_CASE("Hybridized Darcy reproduces the monolithic mixed solve",
          "[MixedSystemForm][MixedSystemHybridization]")
{
   using namespace mixed_system_hybridization;

   // Hybridization of the mixed RT/L2 method is exact: eliminating the element
   // interiors in favour of a single trace unknown per face must return the
   // same discrete solution, not merely a comparable one. Anything above
   // solver tolerance here is a defect in MixedSystemHybridization.
   const int order = GENERATE(0, 1, 2);
   const Element::Type elem = GENERATE(Element::QUADRILATERAL,
                                       Element::TRIANGLE);

   Mesh mesh = Mesh::MakeCartesian2D(4, 4, elem, false, 1.0, 1.0);

   const Result mono = Solve(mesh, order, false);
   const Result hyb  = Solve(mesh, order, true);

   CAPTURE(order, int(elem), mono.solved_size, hyb.solved_size);

   // Hybridization must actually reduce the system it solves.
   REQUIRE(hyb.solved_size < mono.solved_size);

   Vector du(hyb.u), dp(hyb.p);
   du -= mono.u;
   dp -= mono.p;

   REQUIRE(du.Normlinf() < 1e-8 * std::max(mono.u.Normlinf(), real_t(1.0)));
   REQUIRE(dp.Normlinf() < 1e-8 * std::max(mono.p.Normlinf(), real_t(1.0)));

   // ... and the two must agree on the errors as well, to the same tolerance.
   REQUIRE(hyb.err_u == MFEM_Approx(mono.err_u, 1e-12, 1e-8));
   REQUIRE(hyb.err_p == MFEM_Approx(mono.err_p, 1e-12, 1e-8));
}

TEST_CASE("Hybridized Darcy converges at the design order",
          "[MixedSystemForm][MixedSystemHybridization]")
{
   using namespace mixed_system_hybridization;

   // A rate, not a value: this catches a scheme that solves a nearby problem,
   // which comparison against the monolithic path cannot, since both would be
   // wrong together.
   const int order = GENERATE(0, 1, 2);

   Mesh mesh = Mesh::MakeCartesian2D(2, 2, Element::QUADRILATERAL, false,
                                     1.0, 1.0);

   real_t prev_p = -1.0, prev_u = -1.0;
   for (int ref = 0; ref < 3; ref++)
   {
      const Result r = Solve(mesh, order, true);
      if (prev_p > 0.0)
      {
         const real_t rate_p = std::log2(prev_p / r.err_p);
         const real_t rate_u = std::log2(prev_u / r.err_u);
         CAPTURE(order, ref, rate_p, rate_u, r.err_p, r.err_u);
         REQUIRE(rate_p > order + 0.7);
         REQUIRE(rate_u > order + 0.7);
      }
      prev_p = r.err_p;
      prev_u = r.err_u;
      mesh.UniformRefinement();
   }
}

TEST_CASE("Hybridized Darcy in three dimensions on hexahedra",
          "[MixedSystemForm][MixedSystemHybridization]")
{
   using namespace mixed_system_hybridization;

   // Nothing in fem/mixed_system has ever run in 3D: every HDG miniapp and example
   // builds a 2D mesh, so MixedSystemHybridization's three-dimensional face handling
   // is unexercised. Establish that before blaming anything on element type.
   const int order = GENERATE(0, 1, 2);

   Mesh mesh = Mesh::MakeCartesian3D(2, 2, 2, Element::HEXAHEDRON,
                                     1.0, 1.0, 1.0);

   const Result mono = Solve(mesh, order, false);
   const Result hyb  = Solve(mesh, order, true);

   CAPTURE(order, mono.solved_size, hyb.solved_size);

   REQUIRE(hyb.solved_size < mono.solved_size);

   Vector du(hyb.u), dp(hyb.p);
   du -= mono.u;
   dp -= mono.p;

   REQUIRE(du.Normlinf() < 1e-8 * std::max(mono.u.Normlinf(), real_t(1.0)));
   REQUIRE(dp.Normlinf() < 1e-8 * std::max(mono.p.Normlinf(), real_t(1.0)));
}

TEST_CASE("Hybridized Darcy on wedges",
          "[MixedSystemForm][MixedSystemHybridization][Wedge]")
{
   using namespace mixed_system_hybridization;

   // A wedge carries two triangular and three quadrilateral faces, so a single
   // element has mixed face geometry -- the structural difference from every
   // element this code has been run on, and the element the extruded velocity
   // mesh of the application is made of.
   //
   // Order 2 in 3D is minutes rather than seconds, which is more than MFEM's
   // suite budgets for, so it runs only under --all.
   const int order = launch_all_non_regression_tests ? GENERATE(0, 1, 2)
                     : GENERATE(0, 1);

   Mesh mesh = Mesh::MakeCartesian3D(2, 2, 2, Element::WEDGE, 1.0, 1.0, 1.0);
   REQUIRE(mesh.GetElementType(0) == Element::WEDGE);

   const Result mono = Solve(mesh, order, false);
   const Result hyb  = Solve(mesh, order, true);

   CAPTURE(order, mono.solved_size, hyb.solved_size);

   REQUIRE(hyb.solved_size < mono.solved_size);

   Vector du(hyb.u), dp(hyb.p);
   du -= mono.u;
   dp -= mono.p;

   REQUIRE(du.Normlinf() < 1e-8 * std::max(mono.u.Normlinf(), real_t(1.0)));
   REQUIRE(dp.Normlinf() < 1e-8 * std::max(mono.p.Normlinf(), real_t(1.0)));
}

TEST_CASE("Hybridized Darcy converges on wedges",
          "[MixedSystemForm][MixedSystemHybridization][Wedge]")
{
   using namespace mixed_system_hybridization;

   const int order = GENERATE(0, 1, 2);

   Mesh mesh = Mesh::MakeCartesian3D(1, 1, 1, Element::WEDGE, 1.0, 1.0, 1.0);

   real_t prev_p = -1.0, prev_u = -1.0;
   for (int ref = 0; ref < 3; ref++)
   {
      const Result r = Solve(mesh, order, true);
      if (prev_p > 0.0)
      {
         const real_t rate_p = std::log2(prev_p / r.err_p);
         const real_t rate_u = std::log2(prev_u / r.err_u);
         CAPTURE(order, ref, rate_p, rate_u, r.err_p, r.err_u);
         REQUIRE(rate_p > order + 0.7);
         REQUIRE(rate_u > order + 0.7);
      }
      prev_p = r.err_p;
      prev_u = r.err_u;
      mesh.UniformRefinement();
   }
}

// HDGDiffusionIntegrator does not take tau. Its parameter enters as
//
//     tau = td * kappa / h,     1/h = |nor|/det(J)
//
// which the integrator's own source comment states. So holding td fixed while
// refining makes tau grow like 1/h, and a sweep over td at fixed mesh sequence
// measures the coefficient of a 1/h-scaled stabilization rather than tau.
//
// Nguyen, Peraire and Cockburn take eta_d = kappa/ell with ell a fixed length
// of the problem (NPC-1 section 3.6.3), so their tau is O(1). To hold tau at T
// here, pass td = T*h; the meshes are uniform on the unit square, so h = 1/n.
//
// The two scalings are different methods, both legitimate:
//
//     tau fixed (NPC)   flux k+1, scalar k+1
//     td fixed          flux k,   scalar about k+1.5   (scalar superconverges)
//
// measured below and cross-checked against convdiff -p 2 -dg -hb, which
// reproduces NPC-1 Table 1 to within 0.15 of an order when tau is held fixed.

namespace mixed_system_hybridization
{

struct DGRate { real_t p, u; };

/// Solve on a sequence of meshes and return the rates between the two finest.
/// With @a fixed_tau the stabilization is held at T under refinement, which is
/// the NPC scaling; otherwise td is held at T and tau grows like 1/h.
DGRate DGRates(int order, real_t T, bool fixed_tau = true, int nref = 3,
               int n0 = 2, Element::Type elem = Element::QUADRILATERAL)
{
   Mesh mesh = (elem == Element::WEDGE)
               ? Mesh::MakeCartesian3D(n0, n0, n0, elem, 1.0, 1.0, 1.0)
               : Mesh::MakeCartesian2D(n0, n0, elem, false, 1.0, 1.0);

   real_t prev_p = -1.0, prev_u = -1.0;
   DGRate out{0.0, 0.0};
   int n = n0;
   for (int r = 0; r <= nref; r++)
   {
      const real_t td = fixed_tau ? (T / n) : T;
      const Result res = Solve(mesh, order, true, Form::DG, td);
      if (prev_p > 0.0)
      {
         out.p = std::log2(prev_p / res.err_p);
         out.u = std::log2(prev_u / res.err_u);
      }
      prev_p = res.err_p;
      prev_u = res.err_u;
      if (r < nref) { mesh.UniformRefinement(); n *= 2; }
   }
   return out;
}

} // namespace mixed_system_hybridization

TEST_CASE("HDG converges at k+1 in both variables for a fixed tau",
          "[MixedSystemForm][MixedSystemHybridization][HDG]")
{
   using namespace mixed_system_hybridization;

   // The Nguyen-Peraire-Cockburn result: with tau held fixed, both the scalar
   // and the flux converge at the design order.
   //
   // At k = 0 the flux needs tau to be large enough -- measured rates 0.49,
   // 0.67, 0.89, 1.10 at tau = 0.5, 1, 2, 4 -- so the sweep starts at 2 there.
   // That is the opposite of a degradation with large tau, and it is consistent
   // with NPC-1 Example 1, whose stabilization is |c.n| + kappa/ell and so is
   // itself of order 2 for that problem. At k >= 1 the whole range is optimal.
   const int order = GENERATE(0, 1, 2);
   const real_t T = (order == 0) ? GENERATE(2.0, 4.0)
                    : GENERATE(0.5, 1.0, 2.0, 4.0);

   const DGRate r = DGRates(order, T, true);
   CAPTURE(order, T, r.p, r.u);

   REQUIRE(r.p > order + 0.7);
   REQUIRE(r.u > order + 0.7);
}

TEST_CASE("HDG: the 1/h scaling trades flux order for scalar superconvergence",
          "[MixedSystemForm][HDG]")
{
   using namespace mixed_system_hybridization;

   // Holding td fixed instead is a different method, and this pins what it
   // does rather than calling it a degradation: the flux drops to k while the
   // scalar gains about half an order over k+1. Both are real, and confusing
   // this with the NPC scaling is what produced a wrong entry in
   // HDG-REQUIREMENTS section 5, since at a single resolution the two are
   // indistinguishable.
   const int order = GENERATE(1, 2);

   const DGRate fixed_tau = DGRates(order, 1.0, true);
   const DGRate fixed_td  = DGRates(order, 1.0, false);
   CAPTURE(order, fixed_tau.p, fixed_tau.u, fixed_td.p, fixed_td.u);

   REQUIRE(fixed_tau.u > order + 0.7);        // optimal
   REQUIRE(fixed_td.u  < fixed_tau.u - 0.5);  // and the 1/h flux is lower
   REQUIRE(fixed_td.p  > fixed_tau.p);        // while its scalar is higher
}

TEST_CASE("HDG: the discontinuous formulation on wedges",
          "[MixedSystemForm][MixedSystemHybridization][HDG][Wedge]")
{
   using namespace mixed_system_hybridization;

   // The element the application has chosen, in the formulation it will
   // actually use.
   const int order = GENERATE(0, 1, 2);

   const DGRate r = DGRates(order, 1.0, true, 2, 2, Element::WEDGE);
   CAPTURE(order, r.p, r.u);

   REQUIRE(r.p > order + 0.7);
}

TEST_CASE("A boundary face term on the flux mass reaches the hybridized solve",
          "[MixedSystemForm][MixedSystemHybridization]")
{
   using namespace mixed_system_hybridization;

   // BilinearForm::ComputeElementMatrix(), which the hybridized assembly uses
   // to obtain each element's flux mass block, sums the domain integrators
   // only. MixedSystemForm::AssembleFluxMassBdrFaces() is what carries a boundary
   // face integrator of that form into the hybridization, and it does so by
   // calling AssembleFluxMassMatrix() a second time for the element owning the
   // face. So that routine has to accumulate. Assigning instead does not drop
   // the term -- it drops everything else, replacing the element's whole
   // block with the boundary contribution, silently and only on the elements
   // that touch the boundary.
   //
   // RT is the form to test it in, because hybridizing the mixed method is
   // algebraically exact: the monolithic solve assembles the same integrator
   // through BilinearForm::Assemble()'s own boundary face loop, which uses the
   // identical fe2 = fe1 convention, so the two must agree to solver
   // tolerance and the reference is right by construction rather than by
   // measurement.
   const int order = GENERATE(0, 1, 2);
   const Element::Type elem = GENERATE(Element::QUADRILATERAL,
                                       Element::TRIANGLE);
   CAPTURE(order, int(elem));

   Mesh mesh = Mesh::MakeCartesian2D(4, 4, elem, false, 1.0, 1.0);

   const Result mono = Solve(mesh, order, false, Form::RT, 0.5, {0.7});
   const Result hyb  = Solve(mesh, order, true,  Form::RT, 0.5, {0.7});

   Vector du(hyb.u), dp(hyb.p);
   du -= mono.u;
   dp -= mono.p;
   REQUIRE(du.Normlinf() < 1e-8 * std::max(mono.u.Normlinf(), real_t(1.0)));
   REQUIRE(dp.Normlinf() < 1e-8 * std::max(mono.p.Normlinf(), real_t(1.0)));

   // The term has to have done something, or the agreement above is vacuous.
   const Result plain = Solve(mesh, order, true, Form::RT);
   Vector d0(hyb.u);
   d0 -= plain.u;
   REQUIRE(d0.Normlinf() > 1e-3 * plain.u.Normlinf());

   // And the contributions accumulate across integrators as well as with the
   // domain block: two of scale s must equal one of scale 2s. A corner element
   // carries two boundary faces and so makes the same demand of the face loop.
   const Result twice = Solve(mesh, order, true, Form::RT, 0.5, {0.35, 0.35});
   Vector d2(twice.u);
   d2 -= hyb.u;
   REQUIRE(d2.Normlinf() < 1e-8 * std::max(hyb.u.Normlinf(), real_t(1.0)));
}

TEST_CASE("Raviart-Thomas takes its Dirichlet datum on an essential trace",
          "[MixedSystemForm][MixedSystemHybridization]")
{
   using namespace mixed_system_hybridization;

   // The boundary block of the constraint matrix C is registered from the
   // *divergence form's* boundary face markers: MixedSystemForm::Assemble() reads
   // B->GetBFBFI_Marker() and installs constr_flux_integ wherever it finds
   // one. The RT harnesses add no B face integrators at all, so nothing
   // registers one, so lambda on a boundary face has no entry in C -- and the
   // solve, being otherwise well posed through the natural boundary term on
   // the flux right-hand side, returns zero there without complaint.
   //
   // That is the whole of the gap. Supplying the marker closes it, and it
   // costs the discretisation nothing, which is the second half of this case:
   // on the hybridized path the marker's integrator is never assembled. Only
   // AssembleDivLDGFaces(), which the *reduction* branch calls, evaluates
   // B's face integrators; the hybridized branch takes the element matrices
   // alone and gets its face coupling from C. So the object handed to
   // AddBdrFaceIntegrator() here is read for its marker and for nothing else.
   const int order = GENERATE(0, 1, 2);
   const int n = GENERATE(4, 8);
   CAPTURE(order, n);

   Mesh mesh = Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL, false, 1., 1.);

   const Result nat = Solve(mesh, order, true, Form::RT);
   const Result ess = Solve(mesh, order, true, Form::RT, 0.5, {}, true);

   DG_Interface_FECollection trace_coll(order, 2);
   FiniteElementSpace fes_t(&mesh, &trace_coll);
   REQUIRE(fes_t.GetVSize() == nat.t.Size());

   // Without the marker, every boundary trace dof is exactly zero; with it,
   // they carry the datum they were given, to round-off.
   Array<int> bdr_all(mesh.bdr_attributes.Max());
   bdr_all = 1;
   GridFunction tr(&fes_t);
   tr = 0.0;
   FunctionCoefficient pcoeff(pExact);
   tr.ProjectBdrCoefficient(pcoeff, bdr_all);

   Array<int> bdr_dofs;
   fes_t.GetEssentialTrueDofs(bdr_all, bdr_dofs);
   REQUIRE(bdr_dofs.Size() > 0);

   real_t nat_bdr = 0.0, ess_drift = 0.0, datum = 0.0;
   for (int i = 0; i < bdr_dofs.Size(); i++)
   {
      const int d = bdr_dofs[i];
      nat_bdr   = std::max(nat_bdr, std::abs(nat.t(d)));
      ess_drift = std::max(ess_drift, std::abs(ess.t(d) - tr(d)));
      datum     = std::max(datum, std::abs(tr(d)));
   }
   INFO("boundary trace dofs " << bdr_dofs.Size() << " of " << nat.t.Size()
        << ", datum magnitude " << datum);
   REQUIRE(datum > 0.1);
   REQUIRE(nat_bdr == 0.0);
   REQUIRE(ess_drift < 1e-12 * datum);

   // And the two routes are the same discrete method, not merely comparable
   // ones: for RT_k the normal trace on a face is a polynomial of degree k and
   // the trace space is of that degree, so eliminating the essential trace
   // reproduces the natural term <p_D, v.n> exactly.
   Vector du(ess.u), dp(ess.p);
   du -= nat.u;
   dp -= nat.p;
   REQUIRE(du.Normlinf() < 1e-10 * std::max(nat.u.Normlinf(), real_t(1.0)));
   REQUIRE(dp.Normlinf() < 1e-10 * std::max(nat.p.Normlinf(), real_t(1.0)));
   REQUIRE(ess.err_u == MFEM_Approx(nat.err_u, 1e-12, 1e-10));
   REQUIRE(ess.err_p == MFEM_Approx(nat.err_p, 1e-12, 1e-10));

   // The marker's integrator is not assembled: changing it changes nothing.
   const Result other = Solve(mesh, order, true, Form::RT, 0.5, {}, true, 7.0);
   Vector d2(other.u);
   d2 -= ess.u;
   REQUIRE(d2.Normlinf() < 1e-12 * std::max(ess.u.Normlinf(), real_t(1.0)));
}

TEST_CASE("A trace richer than both its elements is exactly redundant",
          "[MixedSystemHybridization]")
{
   using namespace mixed_system_hybridization;

   // Raising the trace degree above the element degree is what p-adaptivity's
   // usual rule -- p_F = max over the two neighbours -- produces on a face
   // between elements of different degree. On a face whose two neighbours are
   // the SAME degree the extra trace modes buy nothing, and this says so
   // exactly rather than approximately: the trace equation for a mode that is
   // L2-orthogonal to everything the elements can put on the face reads
   // -(tau_1 + tau_2) <uhat, mu> = 0, so that mode is annihilated, and the
   // remaining discrete problem is the equal-order one unchanged.
   //
   // That is the measurement behind choosing p_F = min for a p-adaptive trace:
   // max costs dofs and, wherever the two neighbours agree, returns nothing.
   // It is not an argument against max at a genuine p-interface, where the
   // richer element does reach the extra modes; only against paying for it
   // where the degrees already match.
   //
   // This could not be run at all until the HDG face quadrature took the trace
   // element's order into account -- before that the trace-trace block was
   // rank-deficient by one per face and the reduced system was singular. See
   // the note at the top of fem/mixed_system/bilininteg_hdg.cpp.
   const int order = GENERATE(0, 1, 2);
   const int nx = 4;
   CAPTURE(order);

   Mesh mesh = Mesh::MakeCartesian2D(nx, nx, Element::QUADRILATERAL, false,
                                     1.0, 1.0);

   const Result base = Solve(mesh, order, true, Form::DG);
   const Result rich = Solve(mesh, order, true, Form::DG, 0.5, {}, false, -2.0,
                             order + 1);

   // The richer space really is bigger, or the comparison below is vacuous.
   REQUIRE(rich.solved_size > base.solved_size);

   INFO("errors " << base.err_u << " / " << base.err_p << " against "
        << rich.err_u << " / " << rich.err_p);
   REQUIRE(rich.err_u == Approx(base.err_u).margin(1e-12).epsilon(1e-10));
   REQUIRE(rich.err_p == Approx(base.err_p).margin(1e-12).epsilon(1e-10));

   // and the recovered fields agree, not merely their error norms
   Vector du(rich.u);
   du -= base.u;
   Vector dp(rich.p);
   dp -= base.p;
   REQUIRE(du.Normlinf() < 1e-10 * std::max(base.u.Normlinf(), real_t(1.0)));
   REQUIRE(dp.Normlinf() < 1e-10 * std::max(base.p.Normlinf(), real_t(1.0)));
}

namespace mixed_system_reduce_rhs
{

real_t gLoad(const Vector &x) { return x(0) - 2.0 * x(1); }

/// The DG problem of mixed_system_hybridization::Solve(), hybridized, with a load on
/// both blocks so that the reduced right-hand side is nonzero.
void SetUp(MixedSystemForm &mixed_system, FiniteElementSpace &fes_t,
           Coefficient &k,
           Coefficient &natcoeff, Coefficient &gcoeff)
{
   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          k));
   MixedBilinearForm *B = mixed_system.GetFluxDivForm();
   B->AddDomainIntegrator(new VectorDivergenceIntegrator());
   B->AddInteriorFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.)));
   mixed_system.GetPotentialMassForm()->AddInteriorFaceIntegrator(
      new HDGDiffusionIntegrator(k, 0.5));
   mixed_system.GetFluxRHS()->AddBdrFaceIntegrator(
      new VectorBoundaryFluxLFIntegrator(natcoeff));
   mixed_system.GetPotentialRHS()->AddDomainIntegrator(new DomainLFIntegrator(
                                                          gcoeff));

   Array<int> ess_flux_tdofs;
   mixed_system.EnableHybridization(&fes_t, new NormalTraceJumpIntegrator(),
                                    ess_flux_tdofs);
   mixed_system.Assemble();
   mixed_system.GetFluxRHS()->Assemble();
   mixed_system.GetPotentialRHS()->Assemble();
}

/// The in/out contract of @a B on the hybridized FormLinearSystem(). Norms
/// are per rank, which is enough: each rank's true dofs obey it on their own.
void CheckPreloadedB(MixedSystemForm &mixed_system)
{
   Array<int> ess_flux_tdofs;
   BlockVector x(mixed_system.GetOffsets());
   OperatorPtr A;
   Vector X;
   auto form = [&](Vector &B)
   {
      x = 0.0;
      mixed_system.FormLinearSystem(ess_flux_tdofs, x, A, X, B);
      REQUIRE(B.CheckFinite() == 0);
   };
   auto dist = [](const Vector &a, const Vector &b)
   {
      Vector d(a);
      d -= b;
      return d.Normlinf();
   };

   // An empty B is sized and zeroed, so what comes back is the reduction of
   // the mixed right-hand side alone.
   Vector B1;
   form(B1);
   const real_t scale = B1.Normlinf();
   REQUIRE(scale > 0.0);

   // A B that already has the reduced size is a load on the trace, and the
   // reduction is ADDED to it. This is how MixedSystemOperator (miniapps/hdg)
   // brings in a trace LinearForm -- convdiff's Neumann data -- so a
   // ReduceRHS() that overwrote B would drop every such load, silently.
   Vector h(B1.Size());
   for (int i = 0; i < h.Size(); i++) { h(i) = 1.0 + 0.01 * i; }
   Vector B2(h);
   form(B2);
   Vector h_B1(h);
   h_B1 += B1;
   REQUIRE(dist(B2, h_B1) <= 1e-12 * (scale + h.Normlinf()));

   // Hence a second call on the same B returns a running sum (reported as a
   // defect by a consumer reusing one form for several loads), and a fresh
   // right-hand side needs B emptied or zeroed first.
   Vector B3(B1);
   form(B3);
   Vector twice(B1);
   twice *= 2.0;
   REQUIRE(dist(B3, twice) <= 1e-12 * scale);

   B3 = 0.0;
   form(B3);
   REQUIRE(dist(B3, B1) <= 1e-12 * scale);

   B3.Destroy();
   form(B3);
   REQUIRE(dist(B3, B1) <= 1e-12 * scale);
}

} // namespace mixed_system_reduce_rhs

TEST_CASE("Hybridized FormLinearSystem adds the reduction to a preloaded B",
          "[MixedSystemForm][MixedSystemHybridization]")
{
   using namespace mixed_system_reduce_rhs;

   // ReduceRHS() writes the reduction straight into B when the trace space
   // has no prolongation, and through AddMultTranspose() when it has one.
   // The hanging node is what gives it one.
   const bool nc = GENERATE(false, true);
   CAPTURE(nc);

   const int order = 1, dim = 2;
   Mesh mesh = Mesh::MakeCartesian2D(4, 4, Element::QUADRILATERAL);
   if (nc)
   {
      mesh.EnsureNCMesh();
      Array<int> refs({0});
      mesh.GeneralRefinement(refs);
   }

   L2_FECollection u_coll(order, dim, BasisType::GaussLobatto);
   L2_FECollection p_coll(order, dim);
   DG_Interface_FECollection t_coll(order, dim);
   FiniteElementSpace fes_u(&mesh, &u_coll, dim), fes_p(&mesh, &p_coll),
                      fes_t(&mesh, &t_coll);
   REQUIRE((fes_t.GetConformingProlongation() != nullptr) == nc);

   ConstantCoefficient k(1.0);
   FunctionCoefficient natcoeff(mixed_system_hybridization::pNatural);
   FunctionCoefficient gcoeff(gLoad);
   MixedSystemForm mixed_system(&fes_u, &fes_p);
   SetUp(mixed_system, fes_t, k, natcoeff, gcoeff);

   CheckPreloadedB(mixed_system);
}

#ifdef MFEM_USE_MPI
TEST_CASE("Hybridized FormLinearSystem adds the reduction to a preloaded B "
          "on more than one rank",
          "[MixedSystemForm][MixedSystemHybridization][Parallel]")
{
   using namespace mixed_system_reduce_rhs;

   // In parallel B is in trace TRUE dofs and ReduceRHS() always goes through
   // the prolongation, so this is its third branch.
   CAPTURE(Mpi::WorldSize());

   const int order = 1, dim = 2;
   Mesh serial_mesh = Mesh::MakeCartesian2D(4, 4, Element::QUADRILATERAL);
   ParMesh mesh(MPI_COMM_WORLD, serial_mesh);

   L2_FECollection u_coll(order, dim, BasisType::GaussLobatto);
   L2_FECollection p_coll(order, dim);
   DG_Interface_FECollection t_coll(order, dim);
   ParFiniteElementSpace fes_u(&mesh, &u_coll, dim), fes_p(&mesh, &p_coll),
                         fes_t(&mesh, &t_coll);

   ConstantCoefficient k(1.0);
   FunctionCoefficient natcoeff(mixed_system_hybridization::pNatural);
   FunctionCoefficient gcoeff(gLoad);
   ParMixedSystemForm mixed_system(&fes_u, &fes_p);
   SetUp(mixed_system, fes_t, k, natcoeff, gcoeff);

   CheckPreloadedB(mixed_system);
}
#endif // MFEM_USE_MPI

namespace mixed_system_bdr_periodic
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

/// A 2-D triangle mesh made periodic in y. The identification turns the y
/// faces INTERIOR while leaving in the mesh the boundary elements that sat on
/// them, which is the whole point of the case below.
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

/** @brief The same hybridized Darcy problem every time, with one optional
    extra: a boundary face integrator on the potential mass form whose
    velocity is ZERO, so every block it assembles is identically zero. */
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

   PeriodicHDG(int n, int order, bool inert_bdr_integ)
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

      if (inert_bdr_integ && all.Size())
      {
         // Zero velocity: a = b = 0, so every block this writes is exactly
         // zero and it cannot change the discrete problem by arithmetic.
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

   void Solve(BlockVector &out)
   {
      SparseMatrix *Hm = dynamic_cast<SparseMatrix*>(R.Ptr());
      REQUIRE(Hm != nullptr);
      UMFPackSolver lin(*Hm);
      lin.Mult(RHS, X);
      out.Update(sol, mixed_system.GetOffsets());
      mixed_system.RecoverFEMSolution(X, out);
   }
};

} // namespace mixed_system_bdr_periodic

/**
 * @brief A boundary face integrator on a PERIODIC mesh must not reach the
 * interior faces the periodic identification created.
 *
 * Mesh::MakePeriodic identifies the two ends of the mesh, so the faces there
 * become interior -- but the boundary ELEMENTS that sat on them remain, and
 * Mesh::GetBdrElementFaceIndex() still hands back the now-interior face.
 * MixedSystemForm::AssemblePotHDGFaces() used to assemble a potential-mass boundary
 * face integrator on those faces. ComputeAndAssemblePotBdrFaceMatrix() writes
 * ONE element's E, G and H with DenseMatrix::CopyMN, which ASSIGNS, while an
 * interior face's slot holds TWO elements' blocks that the interior pass has
 * already filled -- so the boundary write destroyed element 1's half of E and
 * G and overwrote H, on every periodic-identified face.
 *
 * The integrator's VALUE is irrelevant, because the damage is an assignment
 * rather than an accumulation. That is what this pins, and it is the sharp
 * form: the boundary integrator here has a ZERO velocity, so every block it
 * assembles is exactly zero and adding it must change nothing at all. Before
 * the fix it moved the recovered potential by 23%.
 *
 * This is the potential-mass twin of "A boundary face term on the flux mass
 * reaches the hybridized solve" above -- both are a boundary pass ASSIGNING
 * where it had to accumulate or stay away.
 *
 * Reported by gffp against the NPC pathway, where it also makes the two
 * routes disagree because H has a different destination there. It is not an
 * NPC defect: the condensation route measured here is corrupted on its own.
 */
TEST_CASE("An inert boundary face integrator on a periodic mesh changes nothing",
          "[MixedSystemForm][MixedSystemHybridization]")
{
   using namespace mixed_system_bdr_periodic;

   const int order = GENERATE(0, 1, 2);
   CAPTURE(order);

   PeriodicHDG without(4, order, false);
   PeriodicHDG with(4, order, true);

   BlockVector a, b;
   without.Solve(a);
   with.Solve(b);

   // There is something to get wrong.
   REQUIRE(a.GetBlock(1).Norml2() > 1e-3);

   Vector dp(b.GetBlock(1));
   dp -= a.GetBlock(1);
   Vector dq(b.GetBlock(0));
   dq -= a.GetBlock(0);
   CAPTURE(dp.Norml2(), dq.Norml2(), a.GetBlock(1).Norml2());
   REQUIRE(dp.Norml2() < 1e-12 * a.GetBlock(1).Norml2());
   REQUIRE(dq.Norml2() < 1e-12 * a.GetBlock(0).Norml2());
}

namespace mixed_system_mnlp_face
{

/** @brief The same discrete problem, with one HDG face constraint placed
    either on the LINEAR potential mass form or on the NONLINEAR one, while a
    linear potential mass exists either way.

    `MixedSystemForm::EnableHybridization()`'s constraint chain tests `M_p` first,
    so the `Mnl_p` placement used to reach nobody -- no warning, the
    stabilization simply absent from the assembled system. The two placements
    are the same bilinear form, so the answers must agree. */
struct FaceSlot
{
   Mesh mesh;
   L2_FECollection uc, pc;
   DG_Interface_FECollection tc;
   FiniteElementSpace Vh, Wh, Mh;
   MixedSystemForm mixed_system;
   ConstantCoefficient one{1.0};
   Array<int> ess_flux;

   FaceSlot(int n, int order)
      : mesh(Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL)),
        uc(order, 2, BasisType::GaussLobatto), pc(order, 2), tc(order, 2),
        Vh(&mesh, &uc, 2), Wh(&mesh, &pc), Mh(&mesh, &tc),
        mixed_system(&Vh, &Wh) { }

   /// @a on_nonlinear puts the face constraint on Mnl_p instead of M_p.
   void Build(bool on_nonlinear)
   {
      mixed_system.GetFluxMassForm()->AddDomainIntegrator(
         new VectorMassIntegrator(one));
      mixed_system.GetFluxDivForm()->AddDomainIntegrator(
         new VectorDivergenceIntegrator());
      mixed_system.GetFluxDivForm()->AddBdrFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));

      // A linear potential mass exists in BOTH arms, which is what makes the
      // `if (M_p)` branch fire and is the whole point of the case.
      BilinearForm *Mp = mixed_system.GetPotentialMassForm();
      Mp->AddDomainIntegrator(new MassIntegrator(one));

      if (on_nonlinear)
      {
         NonlinearForm *Mnlp = mixed_system.GetPotentialMassNonlinearForm();
         Mnlp->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));
         Mnlp->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));
      }
      else
      {
         Mp->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));
         Mp->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));
      }

      mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                       ess_flux);
      Array<int> eb(mesh.bdr_attributes.Max());
      eb = 1;
      mixed_system.GetHybridization()->SetEssentialBC(eb);
      mixed_system.Assemble();
      mixed_system.Finalize();
   }

   /// One reduced-system application, which is where a missing face
   /// constraint shows up.
   void Apply(Vector &Sv)
   {
      Vector v(Mh.GetVSize());
      for (int i = 0; i < v.Size(); i++)
      { v[i] = std::sin(0.37 * i + 0.11); }
      Sv.SetSize(Mh.GetVSize());
      mixed_system.GetHybridization()->GetMatrix().Mult(v, Sv);
   }
};

} // namespace mixed_system_mnlp_face

/** @brief A face constraint on the nonlinear potential mass form is read even
    when a linear potential mass form exists.

    The two arms are the same bilinear form in different slots, so agreement
    is exact rather than approximate. It fails on the whole reduced operator
    without the fold: measured, the `Mnl_p` arm reproduced the
    NO-face-constraint answer bit for bit (|r_tr| 2.9217004681959e+00 either
    way, with a loud coefficient that could not hide), because
    `EnableHybridization()`'s `if (M_p)` branch shadows both `Mnl_p` face
    branches. Both lists are covered -- interior and boundary -- since the two
    chains had the defect independently. */
TEST_CASE("A face constraint on the nonlinear potential mass form is read",
          "[MixedSystemForm][MixedSystemHybridization]")
{
   using namespace mixed_system_mnlp_face;

   const int order = GENERATE(1, 2);
   CAPTURE(order);

   Vector on_lin, on_nonlin;
   {
      FaceSlot f(4, order);
      f.Build(false);
      f.Apply(on_lin);
   }
   {
      FaceSlot f(4, order);
      f.Build(true);
      f.Apply(on_nonlin);
   }

   // There is something to get wrong.
   REQUIRE(on_lin.Normlinf() > 1e-3);
   REQUIRE(on_lin.Size() == on_nonlin.Size());

   Vector d(on_lin);
   d -= on_nonlin;
   CAPTURE(on_lin.Normlinf(), on_nonlin.Normlinf(), d.Normlinf());
   REQUIRE(d.Normlinf() <= 1e-12 * on_lin.Normlinf());
}

TEST_CASE("A trace row that is a boundary condition drops the flux constraint",
          "[MixedSystemForm][MixedSystemHybridization][HDG]")
{
   /* MixedSystemHybridization::SetTraceBCAttributes() takes C out of the TRACE row
      on the marked attributes and leaves C^T on the FLUX row, which is the
      asymmetry a condition that REPLACES the conservativity condition needs --
      a boundary face integrator on the potential mass form can add to the row
      but cannot cancel a term in q, that form being in (p, lambda).

      The three sections are one instrument and none of them means much alone.
      The first says the mask acts only where C is; the second says it acts;
      and the third is the one the whole design turns on, because a mask that
      dropped BOTH directions would pass the other two.

      Nothing here is a solution of anything, and nothing needs to be: the
      residual of a fixed state is a linear functional of the blocks, so a
      block that should have left the row either left it or did not. */
   const int order = GENERATE(1, 2);
   CAPTURE(order);

   const int BDR_MARKED = 4;   // one attribute of Cartesian2D's four

   struct Result { Vector r_tr, r_q; };

   // @a constr_everywhere puts the flux constraint on every boundary
   // attribute; false leaves BDR_MARKED without one, so C is already zero
   // there and dropping it has nothing to drop. @a mask asks for the drop.
   // @a tr_bump perturbs the trace on BDR_MARKED only.
   auto run = [order, BDR_MARKED](bool constr_everywhere, bool mask,
                                  real_t tr_bump)
   {
      Mesh mesh = Mesh::MakeCartesian2D(3, 3, Element::QUADRILATERAL);
      const int dim = mesh.Dimension();

      L2_FECollection u_coll(order, dim, BasisType::GaussLobatto);
      L2_FECollection p_coll(order, dim);
      DG_Interface_FECollection t_coll(order, dim);
      FiniteElementSpace Vh(&mesh, &u_coll, dim), Wh(&mesh, &p_coll),
                         Mh(&mesh, &t_coll);

      MixedSystemForm mixed_system(&Vh, &Wh);
      ConstantCoefficient one(1.0);

      mixed_system.GetFluxMassForm()->AddDomainIntegrator(
         new VectorMassIntegrator(one));
      mixed_system.GetFluxDivForm()->AddDomainIntegrator(
         new VectorDivergenceIntegrator());

      // THE marker that decides whether C exists on BDR_MARKED at all:
      // MixedSystemForm::Assemble() installs the flux constraint on exactly the
      // attributes this form's boundary face integrator carries.
      Array<int> bdr_constr(mesh.bdr_attributes.Max());
      bdr_constr = 1;
      if (!constr_everywhere) { bdr_constr[BDR_MARKED - 1] = 0; }
      mixed_system.GetFluxDivForm()->AddBdrFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)),
         bdr_constr);

      // A face term on every boundary, so a marked row is not left empty.
      BilinearForm *M_p = mixed_system.GetPotentialMassForm();
      M_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));
      M_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));

      Array<int> ess_flux;
      mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                       ess_flux);
      MixedSystemHybridization *hyb = mixed_system.GetHybridization();
      hyb->EnableNPC();

      Array<int> bdr_bc(mesh.bdr_attributes.Max());
      bdr_bc = 0;
      bdr_bc[BDR_MARKED - 1] = 1;
      if (mask) { hyb->SetTraceBCAttributes(bdr_bc); }

      mixed_system.Assemble();
      mixed_system.Finalize();

      BlockVector b(mixed_system.GetOffsets()), x(mixed_system.GetOffsets());
      b = 0.0;
      for (int i = 0; i < x.Size(); i++) { x(i) = 0.25 + 0.5*std::sin(1.0*i); }
      Vector x_tr(Mh.GetTrueVSize());
      for (int i = 0; i < x_tr.Size(); i++) { x_tr(i) = 0.3*std::cos(2.0*i); }

      if (tr_bump != 0.)
      {
         // The trace true dofs of BDR_MARKED, and nothing else.
         Array<int> bump;
         Mh.GetEssentialTrueDofs(bdr_bc, bump);
         REQUIRE(bump.Size() > 0);
         for (int i = 0; i < bump.Size(); i++) { x_tr(bump[i]) += tr_bump; }
      }

      Result res;
      BlockVector r(mixed_system.GetOffsets());
      hyb->NPCResidual(b, x, x_tr, r, res.r_tr);
      res.r_q = r.GetBlock(0);
      return res;
   };

   auto maxdiff = [](const Vector &a, const Vector &b)
   {
      REQUIRE(a.Size() == b.Size());
      Vector d(a); d -= b; return d.Normlinf();
   };

   SECTION("with no flux constraint there, marking the row changes nothing")
   {
      const Result off = run(false, false, 0.);
      const Result on  = run(false, true,  0.);
      const real_t d = maxdiff(on.r_tr, off.r_tr);
      CAPTURE(d, off.r_tr.Normlinf());
      // Exactly nothing to drop, so this is the mask's null test.
      REQUIRE(d < 1e-12 * std::max(off.r_tr.Normlinf(), real_t(1.)));
   }

   SECTION("and with one there, it changes the trace row")
   {
      const Result off = run(true, false, 0.);
      const Result on  = run(true, true,  0.);
      const real_t d = maxdiff(on.r_tr, off.r_tr);
      CAPTURE(d, off.r_tr.Normlinf());
      // The size of the change is C q on one attribute's faces; what is
      // asserted is only that it is far above round-off, the value being a
      // property of the fixture rather than of the mechanism.
      REQUIRE(d > 1e-3 * off.r_tr.Normlinf());
   }

   SECTION("while the FLUX row still sees the trace through C^T")
   {
      // Both arms masked, so the only difference is the trace itself. If the
      // mask had dropped C^T as well as C, the flux row could not move --
      // that term is the only route from the trace into it.
      const Result a = run(true, true, 0.);
      const Result b = run(true, true, 0.5);
      const real_t d = maxdiff(a.r_q, b.r_q);
      CAPTURE(d, a.r_q.Normlinf());
      REQUIRE(d > 1e-3 * std::max(a.r_q.Normlinf(), real_t(1.)));
   }
}

namespace mixed_system_tangential_wall
{

/** @brief A rectangle rotated by @a theta, with a velocity along its long
    side: tangential to the walls (boundary attributes 1 and 3) in exact
    arithmetic, and a few ulp off tangential in the computed face normals. */
struct TangentialWallHDG
{
   Mesh mesh;
   L2_FECollection u_coll, p_coll;
   DG_Interface_FECollection t_coll;
   FiniteElementSpace Vh, Wh, Mh;
   ConstantCoefficient one, src;
   Vector vdir;
   VectorConstantCoefficient vel;
   MixedSystemForm mixed_system;
   Array<int> ends, ess_flux, offs;
   BlockVector sol, rhs;
   Vector X, RHS;
   OperatorPtr R;

   static Mesh RotatedRectangle(real_t theta)
   {
      Mesh m = Mesh::MakeCartesian2D(8, 4, Element::QUADRILATERAL, false,
                                     1.0, 0.5);
      for (int v = 0; v < m.GetNV(); v++)
      {
         real_t *x = m.GetVertex(v);
         const real_t a = x[0], b = x[1];
         x[0] = std::cos(theta) * a - std::sin(theta) * b;
         x[1] = std::sin(theta) * a + std::cos(theta) * b;
      }
      m.NodesUpdated();
      return m;
   }

   /// @a on_walls puts the boundary convection on the walls as well as on
   /// the two ends. On the walls it is zero in exact arithmetic.
   TangentialWallHDG(real_t theta, int order, bool on_walls)
      : mesh(RotatedRectangle(theta)),
        u_coll(order, 2, BasisType::GaussLobatto),
        p_coll(order, 2, BasisType::GaussLobatto),
        t_coll(order, 2),
        Vh(&mesh, &u_coll, 2), Wh(&mesh, &p_coll), Mh(&mesh, &t_coll),
        one(1.0), src(1.0), vdir(2),
        vel((vdir(0) = std::cos(theta), vdir(1) = std::sin(theta), vdir)),
        mixed_system(&Vh, &Wh), offs(4)
   {
      mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                             one));

      BilinearForm *M_p = mixed_system.GetPotentialMassForm();
      M_p->AddDomainIntegrator(new ConservativeConvectionIntegrator(vel));
      M_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(one, 4.0));
      M_p->AddInteriorFaceIntegrator(new HDGConvectionUpwindedIntegrator(vel));
      ends.SetSize(mesh.bdr_attributes.Max());
      ends = 1;
      if (!on_walls) { ends[0] = 0; ends[2] = 0; }
      M_p->AddBdrFaceIntegrator(new HDGConvectionUpwindedIntegrator(vel), ends);

      // No boundary flux constraint anywhere: a wall's trace rows hold only
      // what the convection puts there, as on gffp's characteristic walls.
      MixedBilinearForm *B = mixed_system.GetFluxDivForm();
      B->AddDomainIntegrator(new VectorDivergenceIntegrator());
      B->AddInteriorFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));

      mixed_system.GetPotentialRHS()->AddDomainIntegrator(new DomainLFIntegrator(
                                                             src));

      mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                       ess_flux);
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

      X.MakeRef(sol, offs[2], Mh.GetVSize());
      RHS.MakeRef(rhs, offs[2], Mh.GetVSize());
      BlockVector dsol(sol, mixed_system.GetOffsets()), drhs(rhs,
                                                             mixed_system.GetOffsets());
      mixed_system.FormLinearSystem(ess_flux, dsol, drhs, R, X, RHS, true);
   }

   SparseMatrix &Trace()
   {
      SparseMatrix *Hm = dynamic_cast<SparseMatrix*>(R.Ptr());
      REQUIRE(Hm != nullptr);
      return *Hm;
   }

   /// Rows that are not a unit row and whose every entry is below 1e-16:
   /// rows of round-off, which no test for an empty row recognises.
   int RoundOffRows()
   {
      SparseMatrix &H = Trace();
      const int *I = H.GetI();
      const real_t *A = H.GetData();
      int count = 0;
      for (int i = 0; i < H.Height(); i++)
      {
         real_t m = 0.0;
         for (int k = I[i]; k < I[i+1]; k++) { m = std::max(m, std::fabs(A[k])); }
         const bool unit = (I[i+1] == I[i] + 1 && A[I[i]] == 1.0);
         if (!unit && m < 1e-16) { count++; }
      }
      return count;
   }

#ifdef MFEM_USE_SUITESPARSE
   void Solve(BlockVector &out)
   {
      UMFPackSolver lin(Trace());
      lin.Mult(RHS, X);
      REQUIRE(lin.Info[UMFPACK_STATUS] == UMFPACK_OK);
      out.Update(sol, mixed_system.GetOffsets());
      mixed_system.RecoverFEMSolution(X, out);
   }
#endif
};

} // namespace mixed_system_tangential_wall

/**
 * @brief A convection integrator on a wall the velocity is tangential to
 * leaves that wall's trace rows EMPTY, as exact arithmetic does.
 *
 * With no flux constraint on a boundary face, its trace rows hold only what
 * the potential's boundary integrators put there; for
 * HDGConvectionUpwindedIntegrator that is proportional to v.n, which is zero
 * on a characteristic wall. The trace matrix gives an empty row a unit
 * diagonal, and that test is exact. The computed normal is a few ulp off, so
 * v.n came out as 1e-17 -- or exactly 0, depending on the arithmetic path --
 * and the wall rows filled with 1e-18 entries: a singular trace matrix that
 * UMFPack factors with a warning only. gffp met it as NaN on its periodic
 * prism mesh under `MKL_CBWR=COMPATIBLE`, where the same binary is clean on
 * MKL's default path; here a rotation makes the round-off deterministic.
 * HDGSnapNormalVelocity() is the fix.
 *
 * Two forms that are one problem in exact arithmetic: the boundary
 * convection on every boundary face, or on the two ends only. Their trace
 * matrices must be the same matrix, and their solutions the same solution.
 * Before the fix the first has round-off rows (18 of 32 wall rows at
 * theta = 0.3, order 1) and its wall trace dofs are whatever UMFPack makes of
 * them.
 */
TEST_CASE("A convection integrator on a tangential wall leaves its trace rows empty",
          "[MixedSystemForm][MixedSystemHybridization]")
{
   using namespace mixed_system_tangential_wall;

   const real_t theta = GENERATE(0.3, 0.7, 1.1);
   const int order = GENERATE(0, 1, 2);
   CAPTURE(theta, order);

   TangentialWallHDG walls(theta, order, true);
   TangentialWallHDG ends(theta, order, false);

   REQUIRE(walls.RoundOffRows() == 0);
   REQUIRE(ends.RoundOffRows() == 0);

   SparseMatrix &Hw = walls.Trace(), &He = ends.Trace();
   REQUIRE(Hw.Height() == He.Height());
   REQUIRE(Hw.NumNonZeroElems() == He.NumNonZeroElems());
   SparseMatrix *D = Add(1.0, Hw, -1.0, He);
   const real_t dmax = D->MaxNorm();
   delete D;
   CAPTURE(dmax, He.MaxNorm());
   REQUIRE(dmax <= 1e-14 * He.MaxNorm());

#ifdef MFEM_USE_SUITESPARSE
   BlockVector a, b;
   walls.Solve(a);
   ends.Solve(b);
   REQUIRE(a.CheckFinite() == 0);
   REQUIRE(b.CheckFinite() == 0);
   REQUIRE(b.GetBlock(1).Norml2() > 1e-3);

   Vector dp(a.GetBlock(1)), dt(walls.X);
   dp -= b.GetBlock(1);
   dt -= ends.X;
   CAPTURE(dp.Normlinf(), dt.Normlinf(), ends.X.Normlinf());
   REQUIRE(dp.Normlinf() <= 1e-12 * b.GetBlock(1).Normlinf());
   REQUIRE(dt.Normlinf() <= 1e-12 * ends.X.Normlinf());
#endif
}

namespace mixed_system_tangential_wall_npc
{

/// What one assembly mode makes of TangentialWallHDG's forms under NPC.
struct NPCOut
{
   bool taken = false, bdr_taken = false;
   std::unique_ptr<SparseMatrix> S;
};

/** @brief TangentialWallHDG's problem (boundary convection on all four
    sides) on the NPC route, which is where the batched face kernels run:
    they need NPCEnabled(). Returns the reduced gradient at zero. */
void BuildNPC(real_t theta, int order,
              MixedSystemHybridization::AssemblyMode am,
              NPCOut &out)
{
   Mesh mesh = mixed_system_tangential_wall::TangentialWallHDG::RotatedRectangle(
                  theta);
   L2_FECollection u_coll(order, 2, BasisType::GaussLobatto);
   L2_FECollection p_coll(order, 2, BasisType::GaussLobatto);
   DG_Interface_FECollection t_coll(order, 2);
   FiniteElementSpace Vh(&mesh, &u_coll, 2), Wh(&mesh, &p_coll),
                      Mh(&mesh, &t_coll);
   ConstantCoefficient one(1.0);
   Vector vdir(2);
   vdir(0) = std::cos(theta);
   vdir(1) = std::sin(theta);
   VectorConstantCoefficient vel(vdir);

   MixedSystemForm mixed_system(&Vh, &Wh);
   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          one));
   BilinearForm *M_p = mixed_system.GetPotentialMassForm();
   M_p->AddDomainIntegrator(new ConservativeConvectionIntegrator(vel));
   M_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(one, 4.0));
   M_p->AddInteriorFaceIntegrator(new HDGConvectionUpwindedIntegrator(vel));
   M_p->AddBdrFaceIntegrator(new HDGConvectionUpwindedIntegrator(vel));
   MixedBilinearForm *B = mixed_system.GetFluxDivForm();
   B->AddDomainIntegrator(new VectorDivergenceIntegrator());
   B->AddInteriorFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));

   Array<int> ess_flux;
   mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                    ess_flux);
   MixedSystemHybridization *dh = mixed_system.GetHybridization();
   dh->SetAssemblyMode(am);
   dh->EnableNPC();
   mixed_system.Assemble();
   mixed_system.Finalize();

   out.taken = dh->CanBatchPotFaceAssembly();
   out.bdr_taken = dh->CanBatchPotBdrFaceAssembly();

   BlockVector x(mixed_system.GetOffsets());
   x = 0.0;
   Vector x_tr(Mh.GetVSize());
   x_tr = 0.0;
   SparseMatrix *Sm = dynamic_cast<SparseMatrix*>(&dh->NPCGradient(x, x_tr));
   REQUIRE(Sm != nullptr);
   Sm->HostReadData();
   out.S.reset(new SparseMatrix(*Sm));
}

/// TangentialWallHDG::RoundOffRows() on any matrix.
int RoundOffRows(const SparseMatrix &H)
{
   const int *I = H.HostReadI();
   const real_t *A = H.HostReadData();
   int count = 0;
   for (int i = 0; i < H.Height(); i++)
   {
      real_t m = 0.0;
      for (int k = I[i]; k < I[i+1]; k++) { m = std::max(m, std::fabs(A[k])); }
      const bool unit = (I[i+1] == I[i] + 1 && A[I[i]] == 1.0);
      if (!unit && m < 1e-16) { count++; }
   }
   return count;
}

} // namespace mixed_system_tangential_wall_npc

/**
 * @brief The NPC route and its batched face kernels leave a tangential
 * wall's trace rows empty too.
 *
 * gffp's NaN was on the NPC route. Its batched face kernels form u.n on the
 * host in their own preparation loops (HDGFaceScatterBatched(),
 * HDGBdrFaceScatterBatched() and the rest), not through the integrators, so
 * each needs HDGSnapNormalVelocity() of its own. The kernels run only under
 * NPC, so the trunk's case above cannot reach them; this requires them TAKEN,
 * no round-off rows in either mode's reduced gradient, and the two gradients
 * the same matrix.
 */
TEST_CASE("The NPC route leaves a tangential wall's trace rows empty on either assembly",
          "[MixedSystemForm][MixedSystemHybridization]")
{
   using namespace mixed_system_tangential_wall_npc;
   using Mode = MixedSystemHybridization::AssemblyMode;

   const real_t theta = GENERATE(0.3, 0.7, 1.1);
   const int order = GENERATE(0, 1, 2);
   CAPTURE(theta, order);

   NPCOut serial, batched;
   BuildNPC(theta, order, Mode::Serial, serial);
   BuildNPC(theta, order, Mode::Batched, batched);

   REQUIRE_FALSE(serial.bdr_taken);
   REQUIRE(batched.taken);
   REQUIRE(batched.bdr_taken);

   CHECK(RoundOffRows(*serial.S) == 0);
   CHECK(RoundOffRows(*batched.S) == 0);

   REQUIRE(serial.S->Height() == batched.S->Height());
   SparseMatrix *D = Add(1.0, *batched.S, -1.0, *serial.S);
   const real_t dmax = D->MaxNorm();
   delete D;
   CAPTURE(dmax, serial.S->MaxNorm());
   REQUIRE(dmax <= 1e-13 * serial.S->MaxNorm());
}

namespace mixed_system_local_refinement
{

real_t PExact(const Vector &x) { return 1.0 + 0.5 * x(0) - 0.25 * x(1); }

/** @brief The potential the linear recovery returns from the EXACT trace of
    a linear potential (@a p_ex, its projection, is returned beside it), with
    the stabilization at @a a times HDGDiffusionIntegrator's default, so tau h
    ~ @a a, and SetLocalRefinement(@a refine).

    With #bsym the local problem reproduces a linear potential exactly, so
    every bit of the difference is the local solve's own arithmetic. Without
    it the same forms pose a different problem (nothing in the tree uses that
    convention with a hybridization), and only the comparison of the two
    recoveries means anything. */
void Recover(Element::Type et, int order, bool bsym, real_t a, bool refine,
             Vector &p_h, Vector &p_ex,
             MixedSystemHybridization::LocalFactorMode lfm =
                MixedSystemHybridization::LocalFactorMode::Serial,
             bool compensated = false)
{
   Mesh mesh = Mesh::MakeCartesian2D(4, 4, et, true);
   L2_FECollection u_coll(order, 2, BasisType::GaussLobatto);
   L2_FECollection p_coll(order, 2, BasisType::GaussLobatto);
   DG_Interface_FECollection t_coll(order, 2);
   FiniteElementSpace fes_u(&mesh, &u_coll, 2), fes_p(&mesh, &p_coll),
                      fes_t(&mesh, &t_coll);

   ConstantCoefficient one(1.0);
   // Without bsym the potential block enters unflipped; the stabilization
   // takes the other sign there, which keeps every local problem regular.
   ConstantCoefficient tau_q(bsym ? 1.0 : -1.0);
   MixedSystemForm mixed_system(&fes_u, &fes_p, bsym);
   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          one));
   MixedBilinearForm *B = mixed_system.GetFluxDivForm();
   B->AddDomainIntegrator(new VectorDivergenceIntegrator());
   B->AddInteriorFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));
   // A boundary integrator on B puts the trace into every boundary element's
   // local problem, so each one sees its whole boundary datum.
   B->AddBdrFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-2.0)));
   mixed_system.GetPotentialMassForm()->AddInteriorFaceIntegrator(
      new HDGDiffusionIntegrator(tau_q, a));
   mixed_system.GetPotentialMassForm()->AddBdrFaceIntegrator(
      new HDGDiffusionIntegrator(tau_q, a));

   Array<int> ess;
   mixed_system.EnableHybridization(&fes_t, new NormalTraceJumpIntegrator(), ess);
   mixed_system.GetHybridization()->SetLocalRefinement(refine);
   REQUIRE(mixed_system.GetHybridization()->GetLocalRefinement() == refine);
   mixed_system.GetHybridization()->SetCompensatedResidual(compensated);
   mixed_system.GetHybridization()->SetLocalFactorMode(lfm);
   mixed_system.Assemble();

   // Only to form (and factor) the local systems: the trace is not solved
   // for but set to the exact one below.
   BlockVector x(mixed_system.GetOffsets());
   x = 0.0;
   OperatorPtr A;
   Vector X, RHS;
   mixed_system.FormLinearSystem(ess, x, A, X, RHS, true);
   // The route asked for is the route taken.
   REQUIRE(mixed_system.GetHybridization()->CanBatchLocalSolve()
           == (lfm == MixedSystemHybridization::LocalFactorMode::Batched));

   BlockVector ex(mixed_system.GetOffsets());
   ex = 0.0;
   FunctionCoefficient pcoeff(PExact);
   GridFunction pg(&fes_p, ex.GetBlock(1), 0);
   pg.ProjectCoefficient(pcoeff);
   mixed_system.GetHybridization()->ProjectSolution(ex, X);

   BlockVector b(mixed_system.GetOffsets()), sol(mixed_system.GetOffsets());
   b = 0.0;
   sol = 0.0;
   mixed_system.RecoverFEMSolution(X, b, sol);
   p_h = sol.GetBlock(1);
   p_ex = ex.GetBlock(1);
}

real_t RelDiff(const Vector &a, const Vector &b)
{
   REQUIRE(a.Size() == b.Size());
   real_t d = 0.0, s = 0.0;
   for (int i = 0; i < a.Size(); i++)
   {
      d = std::max(d, std::abs(a(i) - b(i)));
      s = std::max(s, std::abs(b(i)));
   }
   return d / s;
}

} // namespace mixed_system_local_refinement

/**
 * @brief SetLocalRefinement() takes back what the local solve's own
 * arithmetic loses at a small tau h.
 *
 * With L2 flux and potential of one degree the Schur complement is held up
 * on the potential's top-degree modes by the stabilization alone, so the
 * recovered potential carries about eps / (tau h) of itself. Here tau h is
 * pushed to 1e-4 and 1e-8 so that double shows it (3e-11 and 1e-6 of the
 * potential); in single precision it shows at meq's tau = 1. One pass gains
 * a fixed factor (about 250 to 2000 here; a second pass gains nothing), which
 * takes the 1e-4 arm to a few 1e-13.
 *
 * The bsym arm has an exact answer, the linear potential. The other
 * convention checks the residual's sign: at tau h = 1 the plain solve is
 * accurate, so a refinement with the right residual moves it by round-off
 * and one with the wrong sign moves it by O(1).
 */
TEST_CASE("A refined local solve recovers the potential to round-off at a small tau",
          "[MixedSystemForm]")
{
   using namespace mixed_system_local_refinement;
   const auto et = GENERATE(Element::TRIANGLE, Element::QUADRILATERAL);
   const int order = GENERATE(1, 2, 3);
   CAPTURE(et, order);

   Vector plain, refined, p_ex;

   SECTION("bsym: the exact potential")
   {
      for (real_t a : {1e-4, 1e-8})
      {
         CAPTURE(a);
         Recover(et, order, true, a, false, plain, p_ex);
         Recover(et, order, true, a, true, refined, p_ex);
         const real_t e_plain = RelDiff(plain, p_ex);
         const real_t e_refined = RelDiff(refined, p_ex);
         // The control: the configuration does reach the loss, ~ eps / a.
         CHECK(e_plain > 5e-16 / a);
         CHECK(e_refined < e_plain / 50);
         if (a == 1e-4) { CHECK(e_refined < 1e-12); }
      }
      // At the default tau h it costs nothing.
      Recover(et, order, true, 1.0, true, refined, p_ex);
      CHECK(RelDiff(refined, p_ex) < 1e-14);
   }

   SECTION("not bsym: the residual's sign")
   {
      Recover(et, order, false, 1.0, false, plain, p_ex);
      Recover(et, order, false, 1.0, true, refined, p_ex);
      CHECK(RelDiff(refined, plain) < 1e-12);
   }
}

/**
 * @brief The batched local solve refines as the element loop does.
 *
 * Under LocalFactorMode::Batched the factorisation keeps its copies of A and
 * D as whole arrays and the refinement's residual is one kernel
 * (HDGLocalResidualBatched()) before a second MultInvBatched(): neither is
 * the per-element code the case above drives. Here both routes run at
 * tau h = 1e-4, where the plain solve loses ~1e-11 of the potential, and the
 * batched refinement must take the same gain and land where the element
 * loop's does. Its device twin is in test_debug_device.cpp.
 */
TEST_CASE("The batched local solve refines as the element loop does",
          "[MixedSystemForm]")
{
   using namespace mixed_system_local_refinement;
   using LFM = MixedSystemHybridization::LocalFactorMode;
   const auto et = GENERATE(Element::TRIANGLE, Element::QUADRILATERAL);
   const int order = GENERATE(1, 2, 3);
   CAPTURE(et, order);

   Vector plain, refined, serial_refined, p_ex;
   Recover(et, order, true, 1e-4, false, plain, p_ex, LFM::Batched);
   Recover(et, order, true, 1e-4, true, refined, p_ex, LFM::Batched);
   Recover(et, order, true, 1e-4, true, serial_refined, p_ex, LFM::Serial);

   const real_t e_plain = RelDiff(plain, p_ex);
   const real_t e_refined = RelDiff(refined, p_ex);
   CHECK(e_plain > 5e-12);
   CHECK(e_refined < e_plain / 50);
   CHECK(e_refined < 1e-12);
   CHECK(RelDiff(refined, serial_refined) < 1e-13);
}

/**
 * @brief Under SetCompensatedResidual() the refinement's residual is a
 * compensated dot product in real_t instead of a double accumulation, on
 * both routes, and it gains what the double one gains.
 *
 * The bsym arm at tau h = 1e-4 against the exact potential and against the
 * double-accumulated refinement; the other convention at tau h = 1, where a
 * residual of the wrong sign would move the answer by O(1).
 */
TEST_CASE("A compensated local refinement gains what the double one gains",
          "[MixedSystemForm]")
{
   using namespace mixed_system_local_refinement;
   using LFM = MixedSystemHybridization::LocalFactorMode;
   const auto et = GENERATE(Element::TRIANGLE, Element::QUADRILATERAL);
   const int order = GENERATE(1, 3);
   const LFM lfm = GENERATE(LFM::Serial, LFM::Batched);
   CAPTURE(et, order, lfm == LFM::Batched);

   Vector plain, refined, comp, p_ex;
   Recover(et, order, true, 1e-4, false, plain, p_ex, lfm);
   Recover(et, order, true, 1e-4, true, refined, p_ex, lfm);
   Recover(et, order, true, 1e-4, true, comp, p_ex, lfm, true);
   const real_t e_plain = RelDiff(plain, p_ex);
   const real_t e_comp = RelDiff(comp, p_ex);
   CAPTURE(e_plain, e_comp, RelDiff(refined, p_ex));
   CHECK(e_plain > 5e-12);
   CHECK(e_comp < e_plain / 50);
   CHECK(e_comp < 1e-12);
   CHECK(RelDiff(comp, refined) < 1e-13);

   Recover(et, order, false, 1.0, false, plain, p_ex, lfm);
   Recover(et, order, false, 1.0, true, comp, p_ex, lfm, true);
   CHECK(RelDiff(comp, plain) < 1e-12);
}

namespace mixed_system_compensated_assembly
{

/// An n x n mesh of @a et on [0,1] x [0.6,1.4], interior vertices moved so
/// that no two elements are alike and a quadrilateral is not a
/// parallelogram; @a nodes: give it nodes of order 1 as well.
Mesh Perturbed(Element::Type et, int n, bool nodes)
{
   Mesh m = Mesh::MakeCartesian2D(n, n, et, true, 1.0, 0.8);
   for (int v = 0; v < m.GetNV(); v++)
   {
      real_t *x = m.GetVertex(v);
      const real_t X = x[0], Y = x[1];
      const bool bdr = X < 1e-12 || X > 1 - 1e-12 || Y < 1e-12
                       || Y > 0.8 - 1e-12;
      x[1] += 0.6;
      if (!bdr)
      {
         x[0] += 0.031 * std::sin(17.3 * X + 5.1 * Y);
         x[1] += 0.027 * std::cos(11.7 * X - 13.9 * Y);
      }
   }
   if (nodes) { m.SetCurvature(1); }
   return m;
}

/// One hybridized linear solve; @a comp: SetCompensatedAssembly().
/// @a coarse: give B's integrator (1) or C's (2) an inexact rule of order 1,
/// which the plain assembly obeys and the exact one does not read.
void Solve(Element::Type et, int order, bool comp,
           MixedSystemHybridization::AssemblyMode am, Vector &sol_out,
           bool &taken, int coarse = 0)
{
   struct Scope
   {
      MixedSystemHybridization::AssemblyMode saved;
      explicit Scope(MixedSystemHybridization::AssemblyMode m)
         : saved(MixedSystemHybridization::GetDefaultAssemblyMode())
      { MixedSystemHybridization::SetDefaultAssemblyMode(m); }
      ~Scope() { MixedSystemHybridization::SetDefaultAssemblyMode(saved); }
   } scope(am);

   Mesh mesh = Perturbed(et, 6, false);
   L2_FECollection u_coll(order, 2, BasisType::GaussLobatto);
   L2_FECollection p_coll(order, 2);
   DG_Interface_FECollection t_coll(order, 2);
   FiniteElementSpace fes_u(&mesh, &u_coll, 2), fes_p(&mesh, &p_coll),
                      fes_t(&mesh, &t_coll);
   ConstantCoefficient one(1.0);
   FunctionCoefficient f([](const Vector &x)
   { return std::sin(3.0 * x(0)) * std::cos(2.0 * x(1)) + 1.0; });
   MixedSystemForm mixed_system(&fes_u, &fes_p);
   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          one));
   MixedBilinearForm *B = mixed_system.GetFluxDivForm();
   auto *div = new VectorDivergenceIntegrator();
   if (coarse == 1) { div->SetIntRule(&IntRules.Get(mesh.GetElementBaseGeometry(0), 1)); }
   B->AddDomainIntegrator(div);
   B->AddBdrFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));
   mixed_system.GetPotentialMassForm()->AddInteriorFaceIntegrator(
      new HDGDiffusionIntegrator(one, 1.0));
   mixed_system.GetPotentialMassForm()->AddBdrFaceIntegrator(
      new HDGDiffusionIntegrator(one, 1.0));
   mixed_system.GetPotentialRHS()->AddDomainIntegrator(new DomainLFIntegrator(f));
   // B's boundary integrator makes every boundary face a zero-flux
   // constraint (so the boundary constraint blocks are exercised), and with
   // no trace datum the problem would be pure Neumann with a source of
   // nonzero mean: singular, and UMFPack would say nothing. A reaction term
   // makes it well posed.
   mixed_system.GetPotentialMassForm()->AddDomainIntegrator(new MassIntegrator(
                                                               one));

   Array<int> ess;
   auto *cint = new NormalTraceJumpIntegrator();
   if (coarse == 2) { cint->SetIntRule(&IntRules.Get(Geometry::SEGMENT, 1)); }
   mixed_system.EnableHybridization(&fes_t, cint, ess);
   MixedSystemHybridization *dh = mixed_system.GetHybridization();
   REQUIRE(dh->CanCompensateAssembly());
   dh->SetCompensatedAssembly(comp);
   taken = dh->GetCompensatedAssembly();
   mixed_system.Assemble();

   BlockVector x(mixed_system.GetOffsets());
   x = 0.0;
   OperatorPtr A;
   Vector X, RHS;
   mixed_system.FormLinearSystem(ess, x, A, X, RHS, true);
   UMFPackSolver lu;
   lu.SetOperator(*A);
   lu.Mult(RHS, X);
   Vector res(RHS.Size());
   A->Mult(X, res);
   res -= RHS;
   REQUIRE(res.CheckFinite() == 0);
   REQUIRE(res.Normlinf() <= 1e-10 * RHS.Normlinf());
   BlockVector b(mixed_system.GetOffsets()), sol(mixed_system.GetOffsets());
   b = 0.0;
   sol = 0.0;
   mixed_system.RecoverFEMSolution(X, b, sol);
   sol_out = sol;
}

} // namespace mixed_system_compensated_assembly

/**
 * @brief The compensated B and C are the exact integrals: against MFEM's own
 * VectorDivergenceIntegrator and NormalTraceJumpIntegrator, in double (where
 * those rules are exact for these integrands), every entry of every element
 * and every side of every face, on a perturbed mesh of triangles or
 * non-parallelogram quadrilaterals, with and without nodes of order 1.
 *
 * What the switch is for -- single precision, where the float basis values
 * and quadrature points leave a defect common to every element -- cannot
 * show in double; the session's measurements are in the doxygen of
 * MixedSystemHybridization::SetCompensatedAssembly().
 */
TEST_CASE("The compensated B and C are the integrators' exact values",
          "[MixedSystemHybridization][HDG]")
{
   using namespace mixed_system_compensated_assembly;
   const auto et = GENERATE(Element::TRIANGLE, Element::QUADRILATERAL);
   const int order = GENERATE(1, 2, 3, 4);
   const bool nodes = GENERATE(false, true);
   CAPTURE(et, order, nodes);

   Mesh mesh = Perturbed(et, 5, nodes);
   L2_FECollection u_coll(order, 2, BasisType::GaussLobatto);
   L2_FECollection p_coll(order, 2);
   DG_Interface_FECollection t_coll(order, 2);
   FiniteElementSpace fes_u(&mesh, &u_coll, 2), fes_p(&mesh, &p_coll),
                      fes_t(&mesh, &t_coll);
   std::string why;
   REQUIRE(HDGCompensatedAssemblyCanBatch(fes_u, fes_p, fes_t, &why));

   // B, element by element.
   Vector emat;
   HDGCompensatedDivBatched(fes_u, fes_p, emat);
   emat.HostRead();
   VectorDivergenceIntegrator bi;
   DenseMatrix elmat;
   real_t worst_b = 0.0;
   const int np = fes_p.GetFE(0)->GetDof(), w = 2 * fes_u.GetFE(0)->GetDof();
   for (int e = 0; e < mesh.GetNE(); e++)
   {
      bi.AssembleElementMatrix2(*fes_u.GetFE(e), *fes_p.GetFE(e),
                                *mesh.GetElementTransformation(e), elmat);
      REQUIRE(elmat.Height() == np);
      REQUIRE(elmat.Width() == w);
      const real_t sc = elmat.MaxMaxNorm();
      REQUIRE(sc > 0.0);
      for (int j = 0; j < w; j++)
         for (int i = 0; i < np; i++)
         {
            worst_b = std::max(worst_b, std::abs(emat(i + np * j + np * w * e)
                                                 - elmat(i, j)) / sc);
         }
   }
   CAPTURE(worst_b);
   CHECK(worst_b < 1e-13);

   // C, every side of every face.
   Array<int> faces, sides;
   for (int f = 0; f < mesh.GetNumFaces(); f++)
   {
      int e1, e2;
      mesh.GetFaceElements(f, &e1, &e2);
      faces.Append(f); sides.Append(0);
      if (e2 >= 0) { faces.Append(f); sides.Append(1); }
   }
   Vector blocks;
   HDGCompensatedTraceJumpBatched(fes_t, fes_u, fes_p, 1.0, faces, sides,
                                  blocks);
   blocks.HostRead();
   NormalTraceJumpIntegrator ci;
   const int nr = w, nt = fes_t.GetFaceElement(0)->GetDof();
   real_t worst_c = 0.0;
   for (int k = 0; k < faces.Size(); k++)
   {
      FaceElementTransformations *FT =
         mesh.GetFaceElementTransformations(faces[k]);
      const int e2 = FT->Elem2No;
      ci.AssembleFaceMatrix(*fes_t.GetFaceElement(faces[k]),
                            *fes_u.GetFE(FT->Elem1No),
                            *fes_u.GetFE(e2 >= 0 ? e2 : FT->Elem1No), *FT,
                            elmat);
      REQUIRE(elmat.Width() == nt);
      const real_t sc = elmat.MaxMaxNorm();
      REQUIRE(sc > 0.0);
      const int r0 = sides[k] ? nr : 0;
      for (int j = 0; j < nt; j++)
         for (int r = 0; r < nr; r++)
         {
            worst_c = std::max(worst_c, std::abs(blocks(r + nr * j + nr * nt * k)
                                                 - elmat(r0 + r, j)) / sc);
         }
   }
   CAPTURE(worst_c);
   CHECK(worst_c < 1e-13);

   // An order the construction does not take is refused, by name.
   L2_FECollection big(HDGCompensatedMaxOrder() + 1, 2);
   FiniteElementSpace fes_big(&mesh, &big);
   REQUIRE_FALSE(HDGCompensatedAssemblyCanBatch(fes_u, fes_big, fes_t, &why));
   REQUIRE(why.find("order") != std::string::npos);
}

/**
 * @brief SetCompensatedAssembly() solves what the plain assembly solves: a
 * hybridized Darcy solve on a perturbed mesh, with the switch on and off,
 * in the Serial and Batched assembly modes, agrees to round-off of the
 * solution -- and not to the bit, so the switch changed the blocks.
 */
TEST_CASE("The compensated assembly solves what the plain assembly solves",
          "[MixedSystemHybridization][HDG]")
{
   using namespace mixed_system_compensated_assembly;
   const auto et = GENERATE(Element::TRIANGLE, Element::QUADRILATERAL);
   const int order = GENERATE(1, 2);
   const auto am = GENERATE(MixedSystemHybridization::AssemblyMode::Serial,
                            MixedSystemHybridization::AssemblyMode::Batched);
   CAPTURE(et, order, (int)am);

   Vector plain, comp;
   bool taken_plain = true, taken_comp = false;
   Solve(et, order, false, am, plain, taken_plain);
   Solve(et, order, true, am, comp, taken_comp);
   REQUIRE_FALSE(taken_plain);
   REQUIRE(taken_comp);
   REQUIRE(comp.CheckFinite() == 0);
   real_t d = 0.0, s = 0.0;
   for (int i = 0; i < plain.Size(); i++)
   {
      d = std::max(d, std::abs(comp(i) - plain(i)));
      s = std::max(s, std::abs(plain(i)));
   }
   CAPTURE(d, s);
   REQUIRE(s > 0.1);
   CHECK(d < 1e-11 * s);
   CHECK(d > 0.0);
}

/**
 * @brief Each of B and C comes from the exact kernel, which a comparison of
 * solves in double cannot show (both assemblies agree to round-off there).
 * Give B's integrator, then C's, an inexact rule: the plain assembly obeys
 * it and moves; the compensated one integrates exactly, does not read it,
 * and so must give the same solution TO THE BIT as with the default rule.
 */
TEST_CASE("The compensated assembly takes neither integrator's rule",
          "[MixedSystemHybridization][HDG]")
{
   using namespace mixed_system_compensated_assembly;
   const auto et = GENERATE(Element::TRIANGLE, Element::QUADRILATERAL);
   const int coarse = GENERATE(1, 2);
   const auto am = GENERATE(MixedSystemHybridization::AssemblyMode::Serial,
                            MixedSystemHybridization::AssemblyMode::Batched);
   CAPTURE(et, coarse, (int)am);
   const int order = 2;
   Vector plain, plain_c, comp, comp_c;
   bool t;
   Solve(et, order, false, am, plain, t);
   Solve(et, order, false, am, plain_c, t, coarse);
   Solve(et, order, true, am, comp, t);
   Solve(et, order, true, am, comp_c, t, coarse);
   real_t moved = 0.0, s = 0.0, same = 0.0;
   for (int i = 0; i < plain.Size(); i++)
   {
      moved = std::max(moved, std::abs(plain_c(i) - plain(i)));
      s = std::max(s, std::abs(plain(i)));
      same = std::max(same, std::abs(comp_c(i) - comp(i)));
   }
   CAPTURE(moved, s, same);
   REQUIRE(moved > 1e-6 * s);
   REQUIRE(same == 0.0);
}

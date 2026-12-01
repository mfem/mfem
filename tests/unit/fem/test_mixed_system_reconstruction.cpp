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

namespace mixed_system_reconstruction
{

// What MixedSystemForm::Reconstruct() does to the local problem it builds, and the
// two ways it used to build the wrong one.
//
// The post-processing solves an element-local problem on spaces one order
// higher, driven by the reconstructed total flux and by the element average
// of the computed potential. Its blocks are lifted from the forms the user
// filled in, and the lift is where both defects live: it read the potential
// mass only off the *linear* form, and it read either mass form's *domain*
// integrators only.
//
// Neither failure aborts. The first returns a potential wrong by orders of
// magnitude -- there is no potential block and no face constraint, so the
// local matrix is singular and gets solved anyway. The second returns a
// potential that is merely missing a term, which on the case it was found on
// still converged at the design order. Both are invisible to a caller, which
// is why they are checked here against a twin that has to agree.

/// The manufactured solution: p vanishes on the boundary of the unit cube,
/// so the natural flux datum is zero and the two formulations below differ
/// only in which form carries the potential mass.
real_t pExact(const Vector &x)
{
   real_t p = 1.0;
   for (int i = 0; i < x.Size(); i++) { p *= std::sin(M_PI * x(i)); }
   return p;
}

/// u = -grad p, the flux of the unit-conductivity problem.
void uExact(const Vector &x, Vector &u)
{
   const int dim = x.Size();
   for (int i = 0; i < dim; i++)
   {
      real_t v = -M_PI * std::cos(M_PI * x(i));
      for (int j = 0; j < dim; j++)
      {
         if (j != i) { v *= std::sin(M_PI * x(j)); }
      }
      u(i) = v;
   }
}

/// -div u = g with u = -grad p, so g = -dim pi^2 p.
real_t gExact(const Vector &x)
{
   return -x.Size() * M_PI * M_PI * pExact(x);
}

/// Everything the reconstruction produces, so that two paths can be compared
/// dof by dof rather than through an error norm that could agree by accident.
/// SetLocalRefinement() for the RECONSTRUCTION of every Solve() below, set
/// after the recovery so that it is the only thing that changes; see the case
/// that sets it.
bool refine_local = false;

struct Post
{
   Vector ut, u_s, p_s, tr_s;
   real_t err_p, err_ps;
};

/// Where the potential mass is put. The two are the same operator; only the
/// form carrying it differs, and with it the code path the lift takes.
enum class PotForm { Linear, Nonlinear };

/// A boundary-face term on the flux mass, of the shape an extension method
/// installs: element-local by construction, which is why it goes on the mass
/// rather than on the constraint. Here it is a plain boundary mass, scaled,
/// so that its effect on the local problem is unambiguous and its size is
/// under the test's control.
class BdrFluxMass : public BilinearFormIntegrator
{
   real_t c;
   Vector shape;
public:
   BdrFluxMass(real_t c_) : c(c_) { }

   using BilinearFormIntegrator::AssembleFaceMatrix;
   void AssembleFaceMatrix(const FiniteElement &el1, const FiniteElement &el2,
                           FaceElementTransformations &Trans,
                           DenseMatrix &elmat) override
   {
      MFEM_VERIFY(Trans.Elem2No < 0, "a boundary face only");

      const int dof = el1.GetDof();
      const int dim = Trans.GetSpaceDim();
      elmat.SetSize(dof * dim);
      elmat = 0.0;
      shape.SetSize(dof);

      const IntegrationRule &ir =
         IntRules.Get(Trans.GetGeometryType(), 2 * el1.GetOrder() + 2);

      for (int q = 0; q < ir.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         Trans.SetAllIntPoints(&ip);
         el1.CalcShape(Trans.GetElement1IntPoint(), shape);

         const real_t w = c * ip.weight * Trans.Weight();
         for (int d = 0; d < dim; d++)
            for (int i = 0; i < dof; i++)
               for (int j = 0; j < dof; j++)
               {
                  elmat(d * dof + i, d * dof + j) += w * shape(i) * shape(j);
               }
      }
   }
};

/// Solve the hybridized HDG problem and post-process it. @a bdr_flux_mass, if
/// non-zero, installs the boundary-face term above on the flux mass.
Post Solve(Mesh &mesh, int order, PotForm pot, real_t td,
           real_t bdr_flux_mass = 0.0)
{
   const int dim = mesh.Dimension();

   L2_FECollection u_coll(order, dim);
   L2_FECollection p_coll(order, dim);
   FiniteElementSpace fes_u(&mesh, &u_coll, dim);
   FiniteElementSpace fes_p(&mesh, &p_coll);

   ConstantCoefficient one(1.0);
   FunctionCoefficient gcoeff(gExact), pcoeff(pExact);
   VectorFunctionCoefficient ucoeff(dim, uExact);

   MixedSystemForm mixed_system(&fes_u, &fes_p);

   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          one));
   if (bdr_flux_mass != 0.0)
   {
      mixed_system.GetFluxMassForm()->AddBdrFaceIntegrator(
         new BdrFluxMass(bdr_flux_mass));
   }

   MixedBilinearForm *B = mixed_system.GetFluxDivForm();
   B->AddDomainIntegrator(new VectorDivergenceIntegrator());
   B->AddInteriorFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));

   if (pot == PotForm::Linear)
   {
      mixed_system.GetPotentialMassForm()->AddInteriorFaceIntegrator(
         new HDGDiffusionIntegrator(one, td));
   }
   else
   {
      mixed_system.GetPotentialMassNonlinearForm()->AddInteriorFaceIntegrator(
         new HDGDiffusionIntegrator(one, td));
   }

   mixed_system.GetPotentialRHS()->AddDomainIntegrator(
      new DomainLFIntegrator(gcoeff, 6, 12));

   Array<int> ess;
   DG_Interface_FECollection trace_coll(order, dim);
   FiniteElementSpace fes_t(&mesh, &trace_coll);
   mixed_system.EnableHybridization(&fes_t, new NormalTraceJumpIntegrator(), ess);
   mixed_system.Assemble();

   BlockVector x(mixed_system.GetOffsets());
   x = 0.0;

   OperatorPtr A;
   Vector X, RHS;
   mixed_system.FormLinearSystem(ess, x, A, X, RHS, true);

   GSSmoother prec;
   GMRESSolver lin;
   lin.SetKDim(500);
   lin.SetMaxIter(5000);
   lin.SetRelTol(1e-14);
   lin.SetAbsTol(1e-16);
   lin.SetPreconditioner(prec);

   if (pot == PotForm::Linear)
   {
      lin.SetOperator(*A);
      lin.Mult(RHS, X);
      REQUIRE(lin.GetConverged());
   }
   else
   {
      // The operator is nonlinear only in the sense that it goes through the
      // nonlinear machinery: every integrator on it is bilinear, so Newton
      // lands on the same answer the linear path does, and that is exactly
      // what makes the two comparable below.
      mixed_system.GetHybridization()->SetLocalNLSolver(
         MixedSystemHybridization::LSsolveType::Newton, 100, 1e-14, 1e-16, -1);

      NewtonSolver newton;
      newton.SetSolver(lin);
      newton.SetOperator(*A);
      newton.SetRelTol(1e-13);
      newton.SetAbsTol(1e-15);
      newton.SetMaxIter(20);
      newton.SetPrintLevel(-1);
      newton.Mult(RHS, X);
      REQUIRE(newton.GetConverged());
   }

   mixed_system.RecoverFEMSolution(X, x);
   mixed_system.GetHybridization()->SetLocalRefinement(refine_local);

   Post res;
   GridFunction ut, u_s, p_s, tr_s;
   mixed_system.Reconstruct(x, X, ut, u_s, p_s, tr_s);

   GridFunction p_h(&fes_p, x.GetBlock(1));

   const int quad_order = 2 * order + 6;
   const IntegrationRule *irs[Geometry::NumGeom];
   for (int i = 0; i < Geometry::NumGeom; i++)
   {
      irs[i] = &(IntRules.Get(i, quad_order));
   }

   res.err_p  = p_h.ComputeL2Error(pcoeff, irs);
   res.err_ps = p_s.ComputeL2Error(pcoeff, irs);
   res.ut = ut;
   res.u_s = u_s;
   res.p_s = p_s;
   res.tr_s = tr_s;
   return res;
}

real_t MaxDiff(const Vector &a, const Vector &b)
{
   REQUIRE(a.Size() == b.Size());
   real_t d = 0.0;
   for (int i = 0; i < a.Size(); i++)
   {
      d = std::max(d, std::abs(a(i) - b(i)));
   }
   return d;
}


/** A non-linear potential term whose Jacobian vanishes identically.

    F(u) = 0: it adds nothing to the residual and nothing to the Jacobian, so
    it cannot change the discrete problem, and a reconstruction that changes
    when it is installed is reading something it should not. It is the sharpest
    form of the case reported from outside, where dF/du vanished on part of the
    domain -- any tabulated profile with a flat segment produces one. */
class NullPotentialNL : public NonlinearFormIntegrator
{
public:
   void AssembleElementVector(const FiniteElement &el, ElementTransformation &Tr,
                              const Vector &elfun, Vector &elvect) override
   {
      elvect.SetSize(el.GetDof());
      elvect = 0.0;
   }

   void AssembleElementGrad(const FiniteElement &el, ElementTransformation &Tr,
                            const Vector &elfun, DenseMatrix &elmat) override
   {
      elmat.SetSize(el.GetDof());
      elmat = 0.0;
   }
};

/// Reconstruct with and without @a null_term installed on the potential mass.
Post SolveWithNullTerm(Mesh &mesh, int order, bool null_term)
{
   const int dim = mesh.Dimension();

   L2_FECollection u_coll(order, dim), p_coll(order, dim);
   FiniteElementSpace fes_u(&mesh, &u_coll, dim), fes_p(&mesh, &p_coll);

   ConstantCoefficient one(1.0);
   FunctionCoefficient gcoeff(gExact), pcoeff(pExact);
   VectorFunctionCoefficient fcoeff(dim, [](const Vector &, Vector &f)
   {
      f = 0.0;
   });
   RatioCoefficient ik(1.0, one);

   MixedSystemForm mixed_system(&fes_u, &fes_p);
   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          one));
   MixedBilinearForm *B = mixed_system.GetFluxDivForm();
   B->AddDomainIntegrator(new VectorDivergenceIntegrator());
   B->AddInteriorFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));

   // The constraint is on the non-linear form either way, so the only
   // difference between the two runs is the domain term below.
   mixed_system.GetPotentialMassNonlinearForm()->AddInteriorFaceIntegrator(
      new HDGDiffusionIntegrator(one, 0.5));
   if (null_term)
   {
      mixed_system.GetPotentialMassNonlinearForm()->AddDomainIntegrator(
         new NullPotentialNL());
   }
   mixed_system.GetPotentialRHS()->AddDomainIntegrator(
      new DomainLFIntegrator(gcoeff, 6, 12));

   Array<int> ess;
   DG_Interface_FECollection trace_coll(order, dim);
   FiniteElementSpace fes_t(&mesh, &trace_coll);
   mixed_system.EnableHybridization(&fes_t, new NormalTraceJumpIntegrator(), ess);
   mixed_system.Assemble();

   BlockVector x(mixed_system.GetOffsets());
   x = 0.0;
   OperatorPtr A;
   Vector X, RHS;
   mixed_system.FormLinearSystem(ess, x, A, X, RHS, true);

   GSSmoother prec;
   GMRESSolver lin;
   lin.SetKDim(500);
   lin.SetMaxIter(5000);
   lin.SetRelTol(1e-14);
   lin.SetAbsTol(1e-16);
   lin.SetPreconditioner(prec);
   mixed_system.GetHybridization()->SetLocalNLSolver(
      MixedSystemHybridization::LSsolveType::Newton, 100, 1e-14, 1e-16, -1);

   NewtonSolver newton;
   newton.SetSolver(lin);
   newton.SetOperator(*A);
   newton.SetRelTol(1e-12);
   newton.SetAbsTol(1e-15);
   newton.SetMaxIter(40);
   newton.SetPrintLevel(-1);
   newton.Mult(RHS, X);
   REQUIRE(newton.GetConverged());

   mixed_system.RecoverFEMSolution(X, x);

   Post res;
   GridFunction ut, u_s, p_s, tr_s;
   mixed_system.Reconstruct(x, X, ut, u_s, p_s, tr_s);

   GridFunction p_h(&fes_p, x.GetBlock(1));
   const int quad_order = 2 * order + 6;
   const IntegrationRule *irs[Geometry::NumGeom];
   for (int i = 0; i < Geometry::NumGeom; i++)
   { irs[i] = &(IntRules.Get(i, quad_order)); }

   res.err_p  = p_h.ComputeL2Error(pcoeff, irs);
   res.err_ps = p_s.ComputeL2Error(pcoeff, irs);
   res.ut = ut;
   res.u_s = u_s;
   res.p_s = p_s;
   res.tr_s = tr_s;
   return res;
}

} // namespace mixed_system_reconstruction

TEST_CASE("Reconstruction reads the potential mass off either form",
          "[MixedSystemForm][Reconstruction]")
{
   using namespace mixed_system_reconstruction;

   // The defect: the lift had an `if (M_p)` and no `else if (Mnl_p)`, so a
   // potential block living entirely on the nonlinear form gave an enriched
   // form with no integrators at all. The local problem then had neither a
   // potential mass nor -- because the hybridization keeps a nonlinear
   // constraint in a different member -- any face constraint, and the
   // singular system was factored and solved without a word. Measured on an
   // application it returned 1e15 where the linear twin returned 1e-6; here
   // it returns NaN. The two solves agree in p_h to solver tolerance, so
   // anything the post-processing produces has to agree too.
   const int dim = GENERATE(2, 3);
   const int order = GENERATE(0, 1, 2);
   CAPTURE(dim, order);

   Mesh mesh = (dim == 2)
               ? Mesh::MakeCartesian2D(4, 4, Element::QUADRILATERAL, false, 1., 1.)
               : Mesh::MakeCartesian3D(2, 2, 2, Element::HEXAHEDRON, 1., 1., 1.);

   const real_t td = 0.5;
   const Post lin = Solve(mesh, order, PotForm::Linear, td);
   const Post nlp = Solve(mesh, order, PotForm::Nonlinear, td);

   // First the premise: the two solves really do produce the same p_h. If
   // they did not, the comparison below would be measuring the solvers.
   INFO("||p_h - p||: linear " << lin.err_p << ", nonlinear " << nlp.err_p);
   REQUIRE(nlp.err_p == MFEM_Approx(lin.err_p, 1e-9, 1e-11));

   // Then the reconstruction itself, dof by dof.
   const real_t scale = std::max(lin.p_s.Normlinf(), real_t(1.0));
   INFO("max |p_s difference| = " << MaxDiff(lin.p_s, nlp.p_s)
        << " against |p_s| = " << lin.p_s.Normlinf());
   REQUIRE(std::isfinite(nlp.p_s.Normlinf()));
   REQUIRE(MaxDiff(lin.ut,   nlp.ut)   < 1e-8 * std::max(lin.ut.Normlinf(),
                                                         real_t(1.0)));
   REQUIRE(MaxDiff(lin.u_s,  nlp.u_s)  < 1e-8 * std::max(lin.u_s.Normlinf(),
                                                         real_t(1.0)));
   REQUIRE(MaxDiff(lin.p_s,  nlp.p_s)  < 1e-8 * scale);
   REQUIRE(MaxDiff(lin.tr_s, nlp.tr_s) < 1e-8 * std::max(lin.tr_s.Normlinf(),
                                                         real_t(1.0)));

   // And the reason anyone calls it: the post-processed potential is the more
   // accurate one. A reconstruction that came back as garbage would pass the
   // agreement test above if both paths were broken the same way.
   INFO("||p_s - p|| = " << nlp.err_ps << " against ||p_h - p|| = " << nlp.err_p);
   REQUIRE(nlp.err_ps < nlp.err_p);
}

TEST_CASE("Reconstruction does not lift a boundary-face term on the flux mass",
          "[MixedSystemForm][Reconstruction]")
{
   using namespace mixed_system_reconstruction;

   // Reported from outside as a defect -- the lift copies the flux mass's
   // domain integrators and nothing else, so a term installed with
   // AddBdrFaceIntegrator, which is how an extension method installs the
   // element-local half of a transferred Dirichlet datum, never reaches the
   // local problem. Carrying it was implemented, and then withdrawn, because
   // it is measurably wrong.
   //
   // The local problem is not the assembled problem restricted to an element.
   // Its trace unknown is free on every face, boundary faces included, and the
   // boundary condition reaches it through the reconstructed total flux and
   // the element average rather than through the forms. A boundary-face term
   // on the flux mass is one half of a boundary condition -- the half that
   // depends on the flux -- and putting it in without the datum half, which
   // the local problem has no way to know and could not use without
   // double-counting against its own free trace, imposes half a condition.
   // On miniapps/hdg/extension at k = 2, problem 1, over the 8x8 to 64x64
   // sequence:
   //
   //            ||p - p*|| at n = 64      rate      ||u - u*||      rate
   //   dropped        1.58e-9             3.80        3.22e-8       3.63
   //   lifted         8.57e-5             1.27        2.43e-4       1.25
   //
   // -- k+2 for the potential either kept or lost, and a factor of 5e4 in the
   // error. So the drop is required, not tolerated, and this case says so: the
   // same solve, reconstructed with and without such a term installed, must
   // give the same answer to the last bit.
   //
   // The term is added after the solve, so nothing about the assembled
   // problem differs between the two calls -- not the hybridization, not the
   // total flux, not the element averages. Whether the *assembly* carries such
   // a term is a separate question with a separate answer: only a tree with
   // AssembleFluxMassBdrFaces(), which the extension work adds, puts it into
   // the solve. Holding the solve fixed makes this case say the same thing
   // either way.
   const int dim = GENERATE(2, 3);
   const int order = GENERATE(0, 1);
   CAPTURE(dim, order);

   Mesh mesh = (dim == 2)
               ? Mesh::MakeCartesian2D(4, 4, Element::QUADRILATERAL, false, 1., 1.)
               : Mesh::MakeCartesian3D(2, 2, 2, Element::HEXAHEDRON, 1., 1., 1.);

   L2_FECollection u_coll(order, dim), p_coll(order, dim);
   FiniteElementSpace fes_u(&mesh, &u_coll, dim), fes_p(&mesh, &p_coll);

   ConstantCoefficient one(1.0);
   FunctionCoefficient gcoeff(gExact);

   MixedSystemForm mixed_system(&fes_u, &fes_p);
   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          one));

   MixedBilinearForm *B = mixed_system.GetFluxDivForm();
   B->AddDomainIntegrator(new VectorDivergenceIntegrator());
   B->AddInteriorFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));

   mixed_system.GetPotentialMassForm()->AddInteriorFaceIntegrator(
      new HDGDiffusionIntegrator(one, 0.5));
   mixed_system.GetPotentialRHS()->AddDomainIntegrator(
      new DomainLFIntegrator(gcoeff, 6, 12));

   Array<int> ess;
   DG_Interface_FECollection trace_coll(order, dim);
   FiniteElementSpace fes_t(&mesh, &trace_coll);
   mixed_system.EnableHybridization(&fes_t, new NormalTraceJumpIntegrator(), ess);
   mixed_system.Assemble();

   BlockVector x(mixed_system.GetOffsets());
   x = 0.0;

   OperatorPtr A;
   Vector X, RHS;
   mixed_system.FormLinearSystem(ess, x, A, X, RHS, true);

   GSSmoother prec;
   GMRESSolver lin;
   lin.SetKDim(500);
   lin.SetMaxIter(5000);
   lin.SetRelTol(1e-14);
   lin.SetAbsTol(1e-16);
   lin.SetPreconditioner(prec);
   lin.SetOperator(*A);
   lin.Mult(RHS, X);
   REQUIRE(lin.GetConverged());
   mixed_system.RecoverFEMSolution(X, x);

   GridFunction ut0, u0, p0, tr0;
   mixed_system.Reconstruct(x, X, ut0, u0, p0, tr0);

   // Now the term, and the same reconstruction again. The output functions
   // are fresh, which is what makes the enriched form be rebuilt rather than
   // reused -- the lift is cached against the spaces it was built for -- so a
   // lift that took boundary faces would show here.
   mixed_system.GetFluxMassForm()->AddBdrFaceIntegrator(new BdrFluxMass(3.0));

   GridFunction ut1, u1, p1, tr1;
   mixed_system.Reconstruct(x, X, ut1, u1, p1, tr1);

   INFO("adding a boundary-face term to the flux mass moved u_s by "
        << MaxDiff(u0, u1) << " and p_s by " << MaxDiff(p0, p1));
   REQUIRE(MaxDiff(ut0, ut1) == 0.0);
   REQUIRE(MaxDiff(u0, u1) == 0.0);
   REQUIRE(MaxDiff(p0, p1) == 0.0);
   REQUIRE(MaxDiff(tr0, tr1) == 0.0);
   REQUIRE(u0.Normlinf() > 0.0);
}

TEST_CASE("Reconstruction leaves the hybridization as it found it",
          "[MixedSystemForm][Reconstruction]")
{
   using namespace mixed_system_reconstruction;

   // MixedSystemHybridization::ReconstructTotalFlux() walked the faces with one
   // DenseMatrix for the constraint block. On an interior face
   // GetCtFaceMatrix() *resets* that matrix onto the stored Ct_data; on a
   // boundary face the constraint integrator assembled into it -- and a
   // DenseMatrix that already has the right shape keeps the pointer it was
   // reset to, so the assembly landed in Ct_data. On a uniform mesh every
   // face has that shape, so every boundary face overwrote the stored block
   // of whichever interior face came before it.
   //
   // The answer the call returns is right -- the corruption is behind it, and
   // the miniapps' numbers do not move. What it damages is the object it was
   // called on. So it is invisible to a driver that solves once, reconstructs
   // once and stops, which is every driver in the tree, and wrong for
   // anything that reconstructs inside a loop: a time step, a Newton
   // iteration, an adaptive pass that estimates and then solves again.
   const int dim = GENERATE(2, 3);
   const int order = GENERATE(0, 1);
   CAPTURE(dim, order);

   Mesh mesh = (dim == 2)
               ? Mesh::MakeCartesian2D(4, 4, Element::QUADRILATERAL, false, 1., 1.)
               : Mesh::MakeCartesian3D(2, 2, 2, Element::HEXAHEDRON, 1., 1., 1.);

   L2_FECollection u_coll(order, dim), p_coll(order, dim);
   FiniteElementSpace fes_u(&mesh, &u_coll, dim), fes_p(&mesh, &p_coll);

   ConstantCoefficient one(1.0);
   FunctionCoefficient gcoeff(gExact);

   MixedSystemForm mixed_system(&fes_u, &fes_p);
   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          one));
   MixedBilinearForm *B = mixed_system.GetFluxDivForm();
   B->AddDomainIntegrator(new VectorDivergenceIntegrator());
   B->AddInteriorFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));
   mixed_system.GetPotentialMassForm()->AddInteriorFaceIntegrator(
      new HDGDiffusionIntegrator(one, 0.5));
   mixed_system.GetPotentialRHS()->AddDomainIntegrator(
      new DomainLFIntegrator(gcoeff, 6, 12));

   Array<int> ess;
   DG_Interface_FECollection trace_coll(order, dim);
   FiniteElementSpace fes_t(&mesh, &trace_coll);
   mixed_system.EnableHybridization(&fes_t, new NormalTraceJumpIntegrator(), ess);
   mixed_system.Assemble();

   BlockVector x(mixed_system.GetOffsets());
   x = 0.0;

   OperatorPtr A;
   Vector X, RHS;
   mixed_system.FormLinearSystem(ess, x, A, X, RHS, true);

   GSSmoother prec;
   GMRESSolver lin;
   lin.SetKDim(500);
   lin.SetMaxIter(5000);
   lin.SetRelTol(1e-14);
   lin.SetAbsTol(1e-16);
   lin.SetPreconditioner(prec);
   lin.SetOperator(*A);
   lin.Mult(RHS, X);
   REQUIRE(lin.GetConverged());
   mixed_system.RecoverFEMSolution(X, x);

   // Recovering the flux and potential from the trace is what reads the
   // stored constraint blocks after the system has been formed -- the reduced
   // operator itself is a SparseMatrix by then and would not notice. So this
   // is the sharp statement: the same trace must give the same solution.
   BlockVector before(mixed_system.GetOffsets());
   before = x;

   GridFunction ut0, u0, p0, tr0;
   mixed_system.Reconstruct(x, X, ut0, u0, p0, tr0);

   BlockVector after(mixed_system.GetOffsets());
   after = 0.0;
   mixed_system.RecoverFEMSolution(X, after);

   INFO("recovering the solution again moved it by " << MaxDiff(before, after)
        << " on a solution of size " << before.Normlinf());
   REQUIRE(MaxDiff(before, after) == 0.0);

   // And the consequence a caller sees: reconstructing twice must give the
   // same answer. It differed by half the field.
   GridFunction ut1, u1, p1, tr1;
   mixed_system.Reconstruct(x, X, ut1, u1, p1, tr1);

   INFO("second reconstruction moved ut by " << MaxDiff(ut0, ut1)
        << " and u_s by " << MaxDiff(u0, u1));
   REQUIRE(MaxDiff(ut0, ut1) == 0.0);
   REQUIRE(MaxDiff(u0, u1) == 0.0);
   REQUIRE(MaxDiff(p0, p1) == 0.0);
   REQUIRE(MaxDiff(tr0, tr1) == 0.0);
}

TEST_CASE("The scalar total flux law agrees with the system one",
          "[MixedSystemHybridization]")
{
   using namespace mixed_system_reconstruction;

   // ReconstructTotalFlux() takes the flux law either as total_flux_fun, whose
   // potential is a real_t, or as total_flux_sys_fun, whose potential is a
   // Vector with one entry per field. The scalar form is the signature this
   // branch inherited; the system form is what the neq > 1 reconstruction
   // needs. Keeping both means a caller written against the old one goes on
   // compiling, and the scalar overload is an adapter, so the thing to pin is
   // that the adapter changes no answer.
   //
   // The two are also required to be unambiguous as overloads, which holds
   // because Vector(int) is explicit: a lambda taking a real_t is not callable
   // with a const Vector &, and vice versa. That is a compile-time property
   // and this file exercises it by having both call sites below.
   const int order = GENERATE(1, 2);
   const int nx = 3;
   CAPTURE(order);

   Mesh mesh = Mesh::MakeCartesian2D(nx, nx, Element::QUADRILATERAL, false,
                                     1.0, 1.0);
   const int dim = mesh.Dimension();

   L2_FECollection u_coll(order, dim);
   L2_FECollection p_coll(order, dim);
   FiniteElementSpace fes_u(&mesh, &u_coll, dim);
   FiniteElementSpace fes_p(&mesh, &p_coll);

   ConstantCoefficient one(1.0);
   FunctionCoefficient gcoeff(gExact);

   MixedSystemForm mixed_system(&fes_u, &fes_p);
   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          one));
   MixedBilinearForm *B = mixed_system.GetFluxDivForm();
   B->AddDomainIntegrator(new VectorDivergenceIntegrator());
   B->AddInteriorFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));
   mixed_system.GetPotentialMassForm()->AddInteriorFaceIntegrator(
      new HDGDiffusionIntegrator(one, 0.5));
   mixed_system.GetPotentialRHS()->AddDomainIntegrator(
      new DomainLFIntegrator(gcoeff, 6, 12));

   Array<int> ess;
   DG_Interface_FECollection trace_coll(order, dim);
   FiniteElementSpace fes_t(&mesh, &trace_coll);
   mixed_system.EnableHybridization(&fes_t, new NormalTraceJumpIntegrator(), ess);
   mixed_system.Assemble();

   BlockVector x(mixed_system.GetOffsets());
   x = 0.0;
   OperatorPtr A;
   Vector X, RHS;
   mixed_system.FormLinearSystem(ess, x, A, X, RHS, true);

   GSSmoother prec;
   GMRESSolver lin;
   lin.SetKDim(500);
   lin.SetMaxIter(5000);
   lin.SetRelTol(1e-14);
   lin.SetAbsTol(1e-16);
   lin.SetPreconditioner(prec);
   lin.SetOperator(*A);
   lin.Mult(RHS, X);
   REQUIRE(lin.GetConverged());
   mixed_system.RecoverFEMSolution(X, x);

   // A law with a term the potential actually reaches, so that the two forms
   // are distinguishable: a constant velocity convects the potential.
   Vector vel(dim);
   vel(0) = 1.7;
   vel(1) = -0.9;

   RT_FECollection ut_coll(order, dim);
   FiniteElementSpace fes_ut(&mesh, &ut_coll);

   GridFunction ut_scalar(&fes_ut), ut_system(&fes_ut);
   ut_scalar = 0.0;
   ut_system = 0.0;

   MixedSystemHybridization *h = mixed_system.GetHybridization();

   h->ReconstructTotalFlux(x, X,
                           [&vel](ElementTransformation &, const Vector &u,
                                  real_t p, Vector &t)
   {
      t = u;
      t.Add(p, vel);
   }, ut_scalar);

   h->ReconstructTotalFlux(x, X,
                           [&vel](ElementTransformation &, const Vector &u,
                                  const Vector &p, Vector &t)
   {
      t = u;
      t.Add(p(0), vel);
   }, ut_system);

   // Not vacuous: the reconstruction has to have produced something.
   REQUIRE(ut_system.Normlinf() > 1e-6);

   Vector d(ut_scalar);
   d -= ut_system;
   INFO("max difference " << d.Normlinf() << " on " << ut_system.Normlinf());
   REQUIRE(d.Normlinf() < 1e-14 * std::max(ut_system.Normlinf(), real_t(1.0)));
}

TEST_CASE("A potential term that contributes nothing changes nothing",
          "[MixedSystemForm][Reconstruction]")
{
   // The local problem the reconstruction solves is a pure Neumann one: the
   // total flux driving it is normally continuous, so the potential is
   // determined only up to a constant and the element average closes it --
   // NPC eq (25). That closure is unconditional, and this is what says so.
   //
   // It used to be skipped whenever a non-convective non-linear potential
   // integrator was merely *present*, on the reasoning that such a term is a
   // non-singular source. A term whose Jacobian vanishes is not, and the
   // matrix was then factored singular in silence -- DenseMatrixInverse
   // ::Factor() returns void and its tolerance is an exact zero, so nothing
   // complained. Measured before the fix, at order 2 on 4x4 through 32x32:
   // the postprocessed potential went from 2.19e-04 to 1.07e+00, and by the
   // finest mesh to 4.5e+12, while the traces went with it.
   using namespace mixed_system_reconstruction;

   const int order = GENERATE(1, 2);
   Mesh mesh = Mesh::MakeCartesian2D(4, 4, Element::QUADRILATERAL);
   CAPTURE(order);

   const Post without = SolveWithNullTerm(mesh, order, false);
   const Post with    = SolveWithNullTerm(mesh, order, true);

   // The forward solve first: if this moved, the term was not inert and the
   // rest of the test would be measuring the wrong thing.
   REQUIRE(with.err_p == Approx(without.err_p).epsilon(1e-12));

   // Every field the local solve produces, not just the potential: they come
   // out of one factorisation, and the traces move with the potential.
   REQUIRE(MaxDiff(with.p_s,  without.p_s)  < 1e-10);
   REQUIRE(MaxDiff(with.tr_s, without.tr_s) < 1e-10);
   REQUIRE(MaxDiff(with.u_s,  without.u_s)  < 1e-10);
   REQUIRE(MaxDiff(with.ut,   without.ut)   < 1e-10);

   // And the postprocessing is still doing its job in both.
   REQUIRE(with.err_ps < 0.5 * with.err_p);
}

// ---------------------------------------------------------------------------
// The rich reconstruction for a system.
//
// The classic postprocessing (HDGPotentialPostprocessor) has always been
// general in vdim, because its local problems do not couple and it can be run
// one field at a time. The rich reconstruction cannot: it solves one mixed
// local problem for the enriched flux, potential AND traces together, so the
// fields share an element matrix and the generalisation is about where each
// field's rows and columns are and about how many closure rows the problem
// needs. Two things carry it, and both are measured below.
//
//  * **The closure count is neq, one per field, each in its own block.** The
//    local problem is driven entirely by the total flux, which lives in an
//    H(div) space with vdim == neq, so field e's own element balance holds
//    identically for each e and each field's potential is fixed only up to a
//    constant. The null space is therefore neq dimensional and neq equations
//    may be dropped -- no fewer, or the matrix is singular, and no more, or
//    information is lost. "Each field's own average in each field's own block"
//    is what the last case here pins.
//  * **Nothing needs to know the space's Ordering.** GetElementVDofs() and
//    GetFaceVDofs() lay an element's or a face's vdofs out field-outermost
//    whatever the global Ordering is, and every block the integrators build --
//    VectorBlockDiagonalIntegrator's, and the base class's HDG face slicer --
//    uses that same layout. So byNODES and byVDIM give the same answer, which
//    the ordering case here checks rather than assumes.
namespace mixed_system_reconstruction_system
{

/// Field e gets its own frequency, so a block read from the wrong place shows
/// up as a wrong answer rather than as a plausible one.
real_t pEx(int e, const Vector &x)
{
   real_t r = 1.0;
   for (int i = 0; i < x.Size(); i++) { r *= std::sin((e + 1) * M_PI * x(i)); }
   return r;
}

real_t gEx(int e, const Vector &x)
{
   return -x.Size() * (e + 1) * (e + 1) * M_PI * M_PI * pEx(e, x);
}

/** @brief A stabilization of size O(1) in place of the integrator's built-in
    O(1/h), which is what makes superconvergence visible at all.

    HDGDiffusionIntegrator's own stabilization is `beta {h^-1 Q}` -- see the
    class comment -- and an LDG-H method stabilized at O(1/h) loses an order in
    the flux, after which no postprocessing can reach k+2. Measured on the
    problem below at k = 1 over 4x4 to 32x32, with the built-in stabilization:

        ||p - p_h||  4.21e-2  6.72e-3  1.19e-3  2.65e-4   rate -> 2.17
        ||p - p*||   1.12e-2  1.15e-3  1.62e-4  3.31e-5   rate -> 2.29
        ||q - q_h||  1.50e-1  3.31e-2  1.11e-2  5.00e-3   rate -> 1.15

    -- the flux at k and the postprocessed potential at k+1, with the classic
    postprocessing giving 2.21 on the same run, so it is the discretisation and
    not the reconstruction. With tau = 1 the same three columns come out at
    2.04, 3.04 and 2.04. That is why this hook is here, and it is worth knowing
    before reading a rate off this integrator's defaults. */
class ConstTau : public HDGStabilization
{
   real_t t;
public:
   ConstTau(real_t t_) : t(t_) { }
   real_t Eval(real_t, real_t, real_t, real_t,
               ElementTransformation &) const override { return t; }
};

/// Everything one solve produces, kept whole so that two runs can be compared
/// dof by dof and not only through an error norm.
struct Sys
{
   std::unique_ptr<Mesh> mesh;
   std::unique_ptr<L2_FECollection> u_coll, p_coll;
   std::unique_ptr<DG_Interface_FECollection> t_coll;
   std::unique_ptr<FiniteElementSpace> fes_u, fes_p, fes_t;
   std::unique_ptr<MixedSystemForm> mixed_system;
   std::unique_ptr<ConstTau> tau;
   BlockVector x;
   Vector X;
   GridFunction ut, u_s, p_s, tr_s;
   std::unique_ptr<GridFunction> q_h, p_h;
   int neq{0};
};

/// L2 error of field @a e of a scalar-range grid function of `vdim == neq`
/// under byNODES: field e is the contiguous dof range [e*nd, (e+1)*nd).
real_t PotFieldError(const GridFunction &gf, int e)
{
   const FiniteElementSpace *fes = gf.FESpace();
   const int nd = fes->GetNDofs();
   FiniteElementSpace scalar(fes->GetMesh(), fes->FEColl());
   GridFunction blk(&scalar);
   for (int i = 0; i < nd; i++) { blk(i) = gf(e * nd + i); }

   FunctionCoefficient c([e](const Vector &x) { return pEx(e, x); });
   const int qo = 2 * fes->GetMaxElementOrder() + 6;
   const IntegrationRule *irs[Geometry::NumGeom];
   for (int i = 0; i < Geometry::NumGeom; i++)
   { irs[i] = &(IntRules.Get(i, qo)); }
   return blk.ComputeL2Error(c, irs);
}

/** @brief The integral of field @a e of @a gf over each element.

    This is the quantity the closure row of the local problem sets, so it is
    the direct read-out of whether each field got a closure of its own. Read
    through GetElementVDofs(), which is field-outermost locally under either
    Ordering, so it does not care which one the space has. */
void ElementIntegrals(const GridFunction &gf, int e, Vector &vals)
{
   const FiniteElementSpace *fes = gf.FESpace();
   Mesh *mesh = fes->GetMesh();
   vals.SetSize(mesh->GetNE());

   Array<int> vdofs;
   Vector loc, shape;
   for (int z = 0; z < mesh->GetNE(); z++)
   {
      const FiniteElement *fe = fes->GetFE(z);
      ElementTransformation *T = mesh->GetElementTransformation(z);
      const int nd = fe->GetDof();
      fes->GetElementVDofs(z, vdofs);
      gf.GetSubVector(vdofs, loc);
      const Vector blk(loc.GetData() + e * nd, nd);
      shape.SetSize(nd);

      const IntegrationRule &ir =
         IntRules.Get(fe->GetGeomType(), 2 * fe->GetOrder() + 4);
      real_t s = 0.0;
      for (int q = 0; q < ir.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         T->SetIntPoint(&ip);
         fe->CalcShape(ip, shape);
         s += ip.weight * T->Weight() * (shape * blk);
      }
      vals(z) = s;
   }
}

/// @a neq copies of the scalar Darcy problem, block diagonal and with a source
/// per field, hybridized, solved together and reconstructed. Block diagonal on
/// purpose: field 0's discrete problem is then *the* scalar problem, so the
/// scalar answer is available as a reference inside the system run.
std::unique_ptr<Sys> Solve(int n, int order, int neq, real_t tau = 1.0,
                           Ordering::Type ord = Ordering::byNODES)
{
   auto S = std::unique_ptr<Sys>(new Sys);
   S->neq = neq;
   const int dim = 2;
   S->mesh.reset(new Mesh(Mesh::MakeCartesian2D(n, n,
                                                Element::QUADRILATERAL)));
   Mesh &mesh = *S->mesh;

   S->u_coll.reset(new L2_FECollection(order, dim));
   S->p_coll.reset(new L2_FECollection(order, dim));
   S->t_coll.reset(new DG_Interface_FECollection(order, dim));
   S->fes_u.reset(new FiniteElementSpace(&mesh, S->u_coll.get(), neq * dim,
                                         ord));
   S->fes_p.reset(new FiniteElementSpace(&mesh, S->p_coll.get(), neq, ord));
   S->fes_t.reset(new FiniteElementSpace(&mesh, S->t_coll.get(), neq, ord));

   ConstantCoefficient one(1.0);
   RatioCoefficient ik(1.0, one);
   VectorFunctionCoefficient gcoeff(neq, [neq](const Vector &x, Vector &v)
   {
      for (int e = 0; e < neq; e++) { v(e) = gEx(e, x); }
   });

   S->mixed_system.reset(new MixedSystemForm(S->fes_u.get(), S->fes_p.get()));
   S->mixed_system->GetFluxMassForm()->AddDomainIntegrator(
      new VectorBlockDiagonalIntegrator(neq, new VectorMassIntegrator(one)));
   MixedBilinearForm *B = S->mixed_system->GetFluxDivForm();
   B->AddDomainIntegrator(
      new VectorBlockDiagonalIntegrator(neq, new VectorDivergenceIntegrator()));
   B->AddInteriorFaceIntegrator(new VectorBlockDiagonalIntegrator(
                                   neq, new TransposeIntegrator(
                                      new DGNormalTraceIntegrator(-1.0))));

   S->tau.reset(new ConstTau(tau));
   std::vector<BilinearFormIntegrator*> hdgs;
   for (int e = 0; e < neq; e++)
   {
      auto *hdg = new HDGDiffusionIntegrator(ik, 0.5);
      if (tau > 0.0) { hdg->SetStabilization(*S->tau); }
      hdgs.push_back(hdg);
   }
   S->mixed_system->GetPotentialMassForm()->AddInteriorFaceIntegrator(
      new VectorBlockDiagonalIntegrator(hdgs));

   auto *glf = new VectorDomainLFIntegrator(gcoeff);
   glf->SetIntRule(&IntRules.Get(mesh.GetElementGeometry(0), 6 * order + 12));
   S->mixed_system->GetPotentialRHS()->AddDomainIntegrator(glf);

   Array<int> ess;
   S->mixed_system->EnableHybridization(
      S->fes_t.get(),
      new VectorBlockDiagonalIntegrator(neq, new NormalTraceJumpIntegrator()),
      ess);
   S->mixed_system->Assemble();

   S->x.Update(S->mixed_system->GetOffsets());
   S->x = 0.0;
   OperatorPtr A;
   Vector RHS;
   S->mixed_system->FormLinearSystem(ess, S->x, A, S->X, RHS, true);

   GSSmoother prec;
   GMRESSolver lin;
   lin.SetKDim(500);
   lin.SetMaxIter(20000);
   lin.SetRelTol(1e-14);
   lin.SetAbsTol(1e-18);
   lin.SetPreconditioner(prec);
   lin.SetOperator(*A);
   lin.Mult(RHS, S->X);
   REQUIRE(lin.GetConverged());
   S->mixed_system->RecoverFEMSolution(S->X, S->x);

   S->q_h.reset(new GridFunction(S->fes_u.get(), S->x.GetBlock(0)));
   S->p_h.reset(new GridFunction(S->fes_p.get(), S->x.GetBlock(1)));

   S->mixed_system->Reconstruct(S->x, S->X, S->ut, S->u_s, S->p_s, S->tr_s);
   return S;
}

} // namespace mixed_system_reconstruction_system

TEST_CASE("The rich reconstruction superconverges field by field",
          "[MixedSystemForm][Reconstruction][System]")
{
   using namespace mixed_system_reconstruction_system;

   // The point of the reconstruction, for a system as for one field: the
   // postprocessed potential gains an order over the computed one. Measured
   // per field over 4x4 to 32x32 with tau = 1, and the whole reason the
   // per-field figures differ is that field e carries frequency (e+1)pi and so
   // is that much less resolved on the same mesh -- the rates are the same
   // asymptotically and the fields are converging towards them from different
   // distances.
   //
   //   k = 1        ||p-p_h||   rate    ||p-p*||   rate
   //   field 0      1.15e-03    2.04    3.38e-05   3.04
   //   field 1      7.63e-03    1.82    4.34e-04   2.82
   //
   //   k = 2        ||p-p_h||   rate    ||p-p*||   rate
   //   field 0      7.94e-06    2.98    7.48e-08   3.96
   //   field 1      1.13e-04    2.87    1.57e-06   3.92
   //
   // Two independent things make this a real check rather than a plausible
   // one. The gain is a full order in every field, which is what k+2 against
   // k+1 means. And the rich reconstruction's answer tracks the classic
   // postprocessing's -- 2.82 against 2.82 and 3.92 against 3.92 in the rows
   // above -- and that path is a different piece of code, general in vdim long
   // before this one was.
   const int neq = GENERATE(1, 2, 3);
   const int order = GENERATE(1, 2);

   // The mesh pair is chosen so that every field is in its asymptotic range,
   // and at k = 1 that costs a refinement: field 2 carries frequency 3pi and
   // over 8x8 to 16x16 gains only 0.59 of an order (1.72 against 2.31) where
   // over 16x16 to 32x32 it gains 0.95 (1.65 against 2.60). Loosening the bar
   // to admit the coarse pair would have made the case pass on a run that does
   // not show the property, so the mesh moved instead of the threshold.
   const int nc = (order == 1) ? 16 : 8;
   CAPTURE(neq, order, nc);

   auto c = Solve(nc, order, neq);
   auto f = Solve(2 * nc, order, neq);

   for (int e = 0; e < neq; e++)
   {
      const real_t p_c = PotFieldError(*c->p_h, e);
      const real_t p_f = PotFieldError(*f->p_h, e);
      const real_t s_c = PotFieldError(c->p_s, e);
      const real_t s_f = PotFieldError(f->p_s, e);

      const real_t rate_p = std::log2(p_c / p_f);
      const real_t rate_s = std::log2(s_c / s_f);
      CAPTURE(e, p_c, p_f, s_c, s_f, rate_p, rate_s);

      // More accurate, and gaining an order rather than merely a constant --
      // the second is the claim that matters and the first alone would not
      // distinguish a better-scaled answer from a better-converging one.
      REQUIRE(s_f < p_f);
      REQUIRE(rate_p > order + 0.5);
      REQUIRE(rate_s > rate_p + 0.7);
   }
}

TEST_CASE("A block-diagonal system's first field is the scalar problem",
          "[MixedSystemForm][Reconstruction][System]")
{
   using namespace mixed_system_reconstruction_system;

   // The sharpest statement available about the generalisation, and it needs
   // no rate: the neq fields here do not couple, so field 0's discrete problem
   // *is* the one-field problem, and every quantity the reconstruction
   // produces for field 0 has to come back the same whether it was solved
   // alone or alongside others. Anything that mislaid a block -- a size that
   // forgot vdim, a closure row in the wrong place, a face right-hand side
   // that contracted the wrong slice of the total flux -- moves this.
   //
   // The agreement is to the linear solver rather than to the bit, and that is
   // not slack in the reconstruction: the neq-field trace system is a
   // different matrix, so GMRES takes a different path to it and stops a
   // different distance from its root. Measured relative differences are
   // ~1e-11 at a solver tolerance of 1e-14.
   const int order = GENERATE(1, 2);
   const int neq = GENERATE(2, 3);
   CAPTURE(order, neq);

   auto one = Solve(8, order, 1);
   auto many = Solve(8, order, neq);

   const real_t e1 = PotFieldError(one->p_s, 0);
   const real_t en = PotFieldError(many->p_s, 0);
   CAPTURE(e1, en);
   REQUIRE(en == Approx(e1).epsilon(1e-8));

   // And the computed solution too, so that a failure above cannot be blamed
   // on the forward solve having landed somewhere else.
   REQUIRE(PotFieldError(*many->p_h, 0)
           == Approx(PotFieldError(*one->p_h, 0)).epsilon(1e-8));

   // Dof by dof, on the enriched potential: the spaces are built by the
   // reconstruction itself, one scalar and one of vdim == neq, so field 0 of
   // the second is the leading dof range of the first under byNODES.
   const int nd = one->p_s.FESpace()->GetNDofs();
   REQUIRE(many->p_s.FESpace()->GetNDofs() == nd);
   real_t dmax = 0.0, ref = 0.0;
   for (int i = 0; i < nd; i++)
   {
      dmax = std::max(dmax, std::abs(many->p_s(i) - one->p_s(i)));
      ref = std::max(ref, std::abs(one->p_s(i)));
   }
   CAPTURE(dmax, ref);
   REQUIRE(dmax < 1e-8 * ref);
}

TEST_CASE("Each field of the reconstruction is closed by its own average",
          "[MixedSystemForm][Reconstruction][System]")
{
   using namespace mixed_system_reconstruction_system;

   // The closure row, read back directly. The local problem is pure Neumann
   // per field, so one equation of each field's block is replaced by
   //
   //     (p*_e, 1)_K = (p_h,e, 1)_K
   //
   // and this walks every element and every field and checks that identity.
   // It is the one place where the structural decision of the generalisation
   // is visible as a number rather than as a rate.
   //
   // What it would catch: neq closure rows all placed in field 0's block --
   // the obvious way to write the loop -- leaves fields 1..neq-1 with their
   // constants free and field 0's block overdetermined. DenseMatrixInverse
   // ::Factor() does not complain about that (its tolerance is an exact zero),
   // so the failure is silent, and the *rates* of the other case here can
   // still look plausible on a coarse mesh. This one cannot: the averages of
   // the unclosed fields are then whatever the singular solve returned.
   const int order = GENERATE(1, 2);
   const int neq = GENERATE(1, 2, 3);
   CAPTURE(order, neq);

   auto S = Solve(4, order, neq);

   for (int e = 0; e < neq; e++)
   {
      Vector got, want;
      ElementIntegrals(S->p_s, e, got);
      ElementIntegrals(*S->p_h, e, want);
      REQUIRE(got.Size() == want.Size());

      real_t dmax = 0.0, ref = 0.0;
      for (int z = 0; z < got.Size(); z++)
      {
         dmax = std::max(dmax, std::abs(got(z) - want(z)));
         ref = std::max(ref, std::abs(want(z)));
      }
      CAPTURE(e, dmax, ref);
      REQUIRE(ref > 0.0);
      REQUIRE(dmax < 1e-12 * ref);
   }
}

TEST_CASE("The reconstruction does not depend on the dof ordering",
          "[MixedSystemForm][Reconstruction][System]")
{
   using namespace mixed_system_reconstruction_system;

   // byNODES puts all of field 0's dofs first and byVDIM interleaves them, so
   // "the fields are contiguous blocks" is a statement about the *global*
   // numbering that only one of the two satisfies. The reconstruction never
   // relies on it: it reads through GetElementVDofs() and GetFaceVDofs(),
   // which lay an element's or a face's vdofs out field-outermost under either
   // Ordering, and it writes back through the same arrays. So neither has to
   // be required and neither has to be special-cased.
   //
   // The comparison is by an error norm against a VectorCoefficient rather
   // than dof by dof, because the two runs number their dofs differently and
   // ComputeL2Error() reads the space instead of assuming a layout. As above,
   // the agreement is the linear solver's: the two trace systems are
   // permutations of each other and GMRES does not commute with a permutation.
   const int order = GENERATE(1, 2);
   const int neq = 2;
   CAPTURE(order, neq);

   auto a = Solve(8, order, neq, 1.0, Ordering::byNODES);
   auto b = Solve(8, order, neq, 1.0, Ordering::byVDIM);

   VectorFunctionCoefficient pall(neq, [neq](const Vector &x, Vector &v)
   {
      for (int e = 0; e < neq; e++) { v(e) = pEx(e, x); }
   });
   const int qo = 2 * order + 8;
   const IntegrationRule *irs[Geometry::NumGeom];
   for (int i = 0; i < Geometry::NumGeom; i++)
   { irs[i] = &(IntRules.Get(i, qo)); }

   const real_t ea = a->p_s.ComputeL2Error(pall, irs);
   const real_t eb = b->p_s.ComputeL2Error(pall, irs);
   CAPTURE(ea, eb);
   REQUIRE(eb == Approx(ea).epsilon(1e-8));

   // The unpostprocessed solve too, so that agreement above cannot be an
   // accident of both runs having solved something else.
   REQUIRE(b->p_h->ComputeL2Error(pall, irs)
           == Approx(a->p_h->ComputeL2Error(pall, irs)).epsilon(1e-8));
}

namespace mixed_system_reconstruction_batched
{

using namespace mixed_system_reconstruction;

/// Which potential form carries the constraint, and whether a domain term
/// rides on the nonlinear one -- meq's shape: a source on Mnl_p that the
/// local problem does not lift, beside a linear face constraint that
/// EnableHybridization() moves to the linear route.
enum class Shape { Linear, NonlinearWithSource };

struct Both
{
   Vector ut[2], u_s[2], p_s[2], tr_s[2];
   bool ut_taken = false, fp_taken = false;
};

/// Solve ONCE, then reconstruct twice from the same solution -- per element
/// (AssemblyMode::Serial) and batched -- so that the two differ in the
/// reconstruction and in nothing else.
void SolveAndReconstruct(Mesh &mesh, int order, Shape shape, Both &out,
                         bool refine = false)
{
   const int dim = mesh.Dimension();
   L2_FECollection u_coll(order, dim);
   L2_FECollection p_coll(order, dim);
   FiniteElementSpace fes_u(&mesh, &u_coll, dim);
   FiniteElementSpace fes_p(&mesh, &p_coll);

   // meq's flux mass: R, a coordinate, as a FunctionCoefficient.
   FunctionCoefficient R([](const Vector &x) { return 1.0 + x(0); });
   ConstantCoefficient small(0.25);
   FunctionCoefficient gcoeff(gExact);

   MixedSystemForm mixed_system(&fes_u, &fes_p);
   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          R));
   MixedBilinearForm *B = mixed_system.GetFluxDivForm();
   B->AddDomainIntegrator(new VectorDivergenceIntegrator());
   B->AddInteriorFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));
   Array<int> bdr(mesh.bdr_attributes.Max());
   bdr = 1;
   B->AddBdrFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-2.0)), bdr);

   if (shape == Shape::Linear)
   {
      BilinearForm *M_p = mixed_system.GetPotentialMassForm();
      M_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(R, 2.0));
      M_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(R, 2.0), bdr);
   }
   else
   {
      NonlinearForm *Mnl_p = mixed_system.GetPotentialMassNonlinearForm();
      Mnl_p->AddDomainIntegrator(new MassIntegrator(small));
      Mnl_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(R, 2.0));
      Mnl_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(R, 2.0), bdr);
   }
   mixed_system.GetPotentialRHS()->AddDomainIntegrator(
      new DomainLFIntegrator(gcoeff, 6, 12));

   Array<int> ess;
   DG_Interface_FECollection trace_coll(order, dim);
   FiniteElementSpace fes_t(&mesh, &trace_coll);
   mixed_system.EnableHybridization(&fes_t, new NormalTraceJumpIntegrator(), ess);
   MixedSystemHybridization *dh = mixed_system.GetHybridization();
   // As meq does. Without it, B's boundary face integrator puts a ZERO-FLUX
   // constraint on every boundary face, and with no trace datum anywhere the
   // GLOBAL problem is a pure Neumann one whose source does not integrate to
   // zero: singular, and with no solution. Measured at k = 0, 3x3 triangles:
   // UMFPack's rcond is 2e-15 and it returns |p_h| = 2.4e15 with a residual
   // of 2.6, without failing. Both reconstructions then post-process that
   // faithfully -- each element's local matrix is the same, condition about
   // 4e2, either way, and the 1e15 arrives through the closure's element
   // average -- so the comparison would be between two answers to nothing.
   //
   // An earlier version of this note blamed the reconstruction's local
   // problems for being singular. They are not; the solve was.
   dh->SetEssentialBC(bdr);
   mixed_system.Assemble();

   BlockVector x(mixed_system.GetOffsets());
   x = 0.0;
   OperatorPtr A;
   Vector X, RHS;
   mixed_system.FormLinearSystem(ess, x, A, X, RHS, true);

   GSSmoother prec;
   GMRESSolver lin;
   lin.SetKDim(500);
   lin.SetMaxIter(5000);
   lin.SetRelTol(1e-14);
   lin.SetAbsTol(1e-16);
   lin.SetPreconditioner(prec);
   if (shape == Shape::Linear)
   {
      lin.SetOperator(*A);
      lin.Mult(RHS, X);
      REQUIRE(lin.GetConverged());
   }
   else
   {
      dh->SetLocalNLSolver(MixedSystemHybridization::LSsolveType::Newton, 100,
                           1e-14, 1e-16, -1);
      NewtonSolver newton;
      newton.SetSolver(lin);
      newton.SetOperator(*A);
      newton.SetRelTol(1e-12);
      newton.SetAbsTol(1e-15);
      newton.SetMaxIter(40);
      newton.SetPrintLevel(-1);
      newton.Mult(RHS, X);
      REQUIRE(newton.GetConverged());
   }
   mixed_system.RecoverFEMSolution(X, x);
   // After the recovery, so that only the reconstruction sees it.
   dh->SetLocalRefinement(refine);

   for (int arm = 0; arm < 2; arm++)
   {
      dh->SetAssemblyMode(arm ? MixedSystemHybridization::AssemblyMode::Batched
                          : MixedSystemHybridization::AssemblyMode::Serial);
      GridFunction ut, u_s, p_s, tr_s;
      mixed_system.Reconstruct(x, X, ut, u_s, p_s, tr_s);
      if (arm)
      {
         out.ut_taken = dh->CanBatchReconstructTotalFlux(*ut.FESpace());
         out.fp_taken = mixed_system.CanBatchReconstruction(ut, u_s, p_s, tr_s);
      }
      // Read on the host, from wherever the kernels left them.
      out.ut[arm] = ut;
      out.u_s[arm] = u_s;
      out.p_s[arm] = p_s;
      out.tr_s[arm] = tr_s;
      for (Vector *v :
           {
              &out.ut[arm], &out.u_s[arm], &out.p_s[arm],
              &out.tr_s[arm]
           })
      {
         v->HostRead();
      }
   }
   dh->SetAssemblyMode(MixedSystemHybridization::AssemblyMode::Serial);
}

/// |a - b|_inf / |a|_inf, after checking that neither carries a NaN.
real_t RelDiff(const Vector &a, const Vector &b)
{
   REQUIRE(a.Size() == b.Size());
   REQUIRE(a.CheckFinite() == 0);
   REQUIRE(b.CheckFinite() == 0);
   Vector d(a);
   d -= b;
   const real_t s = a.Normlinf();
   REQUIRE(s > 0.0);
   return d.Normlinf() / s;
}

} // namespace mixed_system_reconstruction_batched

/**
 * @brief The batched reconstruction reproduces the per-element one, on all
 * four outputs.
 *
 * ONE solution, reconstructed twice, so the comparison sees the
 * reconstruction and nothing else. The total flux, the enriched flux and the
 * enriched potential are element-local or face-local and must agree to
 * round-off; the enriched TRACE is the one order-dependent output -- the
 * serial replay leaves the last writer's value on every face -- and the
 * batched route reproduces it by making that element the face's owner, so it
 * must agree to round-off as well. A trace written by the wrong side would
 * be off by O(1) on interior faces (2% of its norm, measured on the threaded
 * replay's note).
 *
 * Both routes must have been TAKEN: CanBatchReconstructTotalFlux() and
 * CanBatchReconstruction() are asked of the batched arm.
 *
 * meq's shape is the second: a domain term on the NONLINEAR potential form
 * that the local problem drops, beside a linear face constraint, with R as a
 * FunctionCoefficient on the flux mass and on the stabilization, and a
 * boundary constraint integrator -- which the total-flux face pass reaches
 * through its own list.
 */
TEST_CASE("The batched reconstruction reproduces the per-element one",
          "[MixedSystemForm][Reconstruction][BatchedLinAlg][GPU]")
{
   using namespace mixed_system_reconstruction_batched;

   const int geom = GENERATE(0, 1, 2);
   const int order = GENERATE(0, 1, 2);
   const Shape shape = GENERATE(Shape::Linear, Shape::NonlinearWithSource);
   const char *names[3] = {"triangles", "quadrilaterals", "hexahedra"};
   CAPTURE(names[geom], order, (int)shape);

   Mesh mesh = (geom == 0)
               ? Mesh::MakeCartesian2D(5, 4, Element::TRIANGLE, true, 1.0, 1.0)
               : (geom == 1)
               ? Mesh::MakeCartesian2D(5, 4, Element::QUADRILATERAL, true, 1.0, 1.0)
               : Mesh::MakeCartesian3D(2, 3, 2, Element::HEXAHEDRON);
   mesh.Transform([](const Vector &x, Vector &y)
   {
      y = x;
      y(0) += 0.11 * x(1);
      y(1) += 0.05 * x(0) * x(0);
   });

   REQUIRE(mesh.GetNodes() == nullptr);
   Both b;
   SolveAndReconstruct(mesh, order, shape, b);
   REQUIRE(b.ut_taken);
   REQUIRE(b.fp_taken);
   // The batched routes left the mesh without nodes, as the per-element ones
   // do; see HDGElementGeometry.
   REQUIRE(mesh.GetNodes() == nullptr);

   const real_t tol = 1e-11;
   CHECK(RelDiff(b.ut[0], b.ut[1]) < tol);
   CHECK(RelDiff(b.u_s[0], b.u_s[1]) < tol);
   CHECK(RelDiff(b.p_s[0], b.p_s[1]) < tol);
   CHECK(RelDiff(b.tr_s[0], b.tr_s[1]) < tol);
}

namespace mixed_system_reconstruction
{

/** The dual flux D(p) (u + c), with D(p) = 1/(1 + p^2) and a constant vector
    c: a law AFFINE in the flux, whose value at zero flux is g = D(p) c. At
    c = 0 it is a plain FunctionDiffusionFlux law.

    A constant c is what makes it testable without an exact solution. The
    discrete problem with c is the one without, with the flux moved by -c and
    nothing else: the flux row only ever sees u_h + c, (div c, w) vanishes on
    every element, and c . n cancels across every interior face. So the
    potential, the trace and the reconstructed total flux's divergence are the
    same in both, and a reconstruction that carries the law whole must return
    the same p* and trace in both. One that drops g solves D u* = -grad p* in
    place of D (u* + c) = -grad p*, with the same total flux on the faces, and
    its p* moves by about |c| h. */
class ShiftedFlux : public MixedFluxFunction
{
   Vector c;
   static real_t D(real_t p) { return 1.0 / (1.0 + p * p); }
   static real_t dD(real_t p)
   {
      const real_t s = 1.0 + p * p;
      return -2.0 * p / (s * s);
   }

public:
   ShiftedFlux(const Vector &c_) : MixedFluxFunction(1, c_.Size()), c(c_) { }

   real_t ComputeDualFlux(const Vector &state, const DenseMatrix &flux,
                          ElementTransformation &,
                          DenseMatrix &dual) const override
   {
      const real_t d = D(state(0));
      dual.SetSize(1, dim);
      for (int i = 0; i < dim; i++) { dual(0, i) = d * (flux(0, i) + c(i)); }
      return d;
   }

   real_t ComputeFlux(const Vector &, ElementTransformation &,
                      DenseMatrix &flux) const override
   {
      flux = 0.0;
      return 0.0;
   }

   void ComputeDualFluxJacobian(const Vector &state, const DenseMatrix &flux,
                                ElementTransformation &, DenseMatrix &J_u,
                                DenseMatrix &J_F) const override
   {
      const real_t p = state(0);
      J_F.Diag(D(p), dim);
      J_u.SetSize(dim, 1);
      for (int i = 0; i < dim; i++) { J_u(i, 0) = dD(p) * (flux(0, i) + c(i)); }
   }
};

real_t LawDatum(const Vector &x) { return x(0) * x(1) + 0.5; }
real_t LawNatural(const Vector &x) { return -LawDatum(x); }
real_t LawSource(const Vector &x) { return 1.0 + x(0); }

/// A solve under ShiftedFlux and its reconstruction.
struct LawPost
{
   Vector X, u_h, p_h;
   Post post;
   /// The same solve reconstructed again after a boundary-face term was put
   /// on the flux mass form, when asked for.
   Post post_bdr;
   /// The same solve reconstructed again under AssemblyMode::Batched, when
   /// asked for, and whether the batched reconstruction took it.
   Post post_batched;
   bool fp_taken = false;
   /// The same solve reconstructed again under AssemblyMode::Threaded with
   /// the integrators promised thread-safe, when asked for.
   Post post_threaded;
   int newton_its;
};

Post CopyPost(const GridFunction &ut, const GridFunction &u_s,
              const GridFunction &p_s, const GridFunction &tr_s)
{
   Post res;
   res.ut = ut;
   res.u_s = u_s;
   res.p_s = p_s;
   res.tr_s = tr_s;
   res.err_p = res.err_ps = 0.0;
   return res;
}

/** The law on the block nonlinear form and no flux mass form at all, which is
    the configuration Reconstruct() freezes; hybridized, Newton outside and
    inside. @a rt picks a Raviart-Thomas flux with the datum natural, else an
    L2 flux with the datum an essential trace. @a bdr_mass_after puts a
    boundary-face term on the flux mass form after the solve -- which CREATES
    that form -- and reconstructs again into LawPost::post_bdr. */
LawPost SolveLaw(Mesh &mesh, int order, bool rt, const Vector &c,
                 MixedSystemHybridization::LPrecType lprec,
                 bool bdr_mass_after = false, bool batched_after = false,
                 bool threaded_after = false)
{
   const int dim = mesh.Dimension();

   std::unique_ptr<FiniteElementCollection> u_coll;
   if (rt) { u_coll.reset(new RT_FECollection(order, dim)); }
   else    { u_coll.reset(new L2_FECollection(order, dim)); }
   L2_FECollection p_coll(order, dim);
   DG_Interface_FECollection t_coll(order, dim);
   FiniteElementSpace fes_u(&mesh, u_coll.get(), rt ? 1 : dim);
   FiniteElementSpace fes_p(&mesh, &p_coll);
   FiniteElementSpace fes_t(&mesh, &t_coll);

   // Everything the forms keep a pointer to, declared before them.
   ShiftedFlux law(c);
   ConstantCoefficient one(1.0);
   FunctionCoefficient datum(LawDatum), natural(LawNatural), source(LawSource);
   Array<int> bdr(mesh.bdr_attributes.Max());
   bdr = 1;

   MixedSystemForm mixed_system(&fes_u, &fes_p);
   mixed_system.GetBlockNonlinearForm()->AddDomainIntegrator(
      new MixedConductionNLFIntegrator(law));

   MixedBilinearForm *B = mixed_system.GetFluxDivForm();
   if (rt)
   {
      B->AddDomainIntegrator(new VectorFEDivergenceIntegrator);
      mixed_system.GetFluxRHS()->AddBoundaryIntegrator(
         new VectorFEBoundaryFluxLFIntegrator(natural));
   }
   else
   {
      const real_t td = 2.0 * mesh.GetElementSize(0);
      B->AddDomainIntegrator(new VectorDivergenceIntegrator);
      B->AddInteriorFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-1.)));
      B->AddBdrFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-2.)), bdr);
      mixed_system.GetPotentialMassForm()->AddInteriorFaceIntegrator(
         new HDGDiffusionIntegrator(one, td));
      mixed_system.GetPotentialMassForm()->AddBdrFaceIntegrator(
         new HDGDiffusionIntegrator(one, td), bdr);
   }
   mixed_system.GetPotentialRHS()->AddDomainIntegrator(new DomainLFIntegrator(
                                                          source));

   Array<int> ess;
   mixed_system.EnableHybridization(&fes_t, new NormalTraceJumpIntegrator, ess);
   if (!rt) { mixed_system.GetHybridization()->SetEssentialBC(bdr); }
   mixed_system.Assemble();
   mixed_system.GetHybridization()->SetLocalNLSolver(
      MixedSystemHybridization::LSsolveType::Newton, 100, 1e-14, 1e-16, -1);
   mixed_system.GetHybridization()->SetLocalNLPreconditioner(lprec);

   BlockVector x(mixed_system.GetOffsets());
   x = 0.0;
   OperatorPtr op;
   Vector X, RHS;
   if (!rt)
   {
      GridFunction tr0(&fes_t);
      tr0 = 0.0;
      tr0.ProjectBdrCoefficient(datum, bdr);
      X = tr0;
   }
   mixed_system.FormLinearSystem(ess, x, op, X, RHS, true);

   GSSmoother prec;
   GMRESSolver lin;
   lin.SetKDim(500);
   lin.SetMaxIter(5000);
   lin.SetRelTol(1e-14);
   lin.SetAbsTol(0.0);
   lin.SetPreconditioner(prec);

   NewtonSolver newton;
   newton.SetSolver(lin);
   newton.SetOperator(*op);
   newton.SetRelTol(1e-13);
   newton.SetAbsTol(1e-15);
   newton.SetMaxIter(50);
   newton.SetPrintLevel(-1);
   newton.Mult(RHS, X);
   REQUIRE(newton.GetConverged());

   mixed_system.RecoverFEMSolution(X, x);

   LawPost res;
   res.X = X;
   res.u_h = x.GetBlock(0);
   res.p_h = x.GetBlock(1);
   res.newton_its = newton.GetNumIterations();

   GridFunction ut, u_s, p_s, tr_s;
   mixed_system.Reconstruct(x, X, ut, u_s, p_s, tr_s);
   res.post = CopyPost(ut, u_s, p_s, tr_s);

   if (threaded_after)
   {
      MixedSystemHybridization *dh = mixed_system.GetHybridization();
      dh->SetIntegratorsThreadSafe();
      dh->SetAssemblyMode(MixedSystemHybridization::AssemblyMode::Threaded);
      GridFunction ut1, u1, p1, tr1;
      mixed_system.Reconstruct(x, X, ut1, u1, p1, tr1);
      res.post_threaded = CopyPost(ut1, u1, p1, tr1);
      dh->SetAssemblyMode(MixedSystemHybridization::AssemblyMode::Serial);
   }

   if (batched_after)
   {
      MixedSystemHybridization *dh = mixed_system.GetHybridization();
      dh->SetAssemblyMode(MixedSystemHybridization::AssemblyMode::Batched);
      GridFunction ut1, u1, p1, tr1;
      mixed_system.Reconstruct(x, X, ut1, u1, p1, tr1);
      res.fp_taken = mixed_system.CanBatchReconstruction(ut1, u1, p1, tr1);
      res.post_batched = CopyPost(ut1, u1, p1, tr1);
      for (Vector *v :
           {
              &res.post_batched.ut, &res.post_batched.u_s,
              &res.post_batched.p_s, &res.post_batched.tr_s
           })
      {
         v->HostRead();
      }
      dh->SetAssemblyMode(MixedSystemHybridization::AssemblyMode::Serial);
   }

   if (bdr_mass_after)
   {
      mixed_system.GetFluxMassForm()->AddBdrFaceIntegrator(new BdrFluxMass(3.0));
      GridFunction ut1, u1, p1, tr1;
      mixed_system.Reconstruct(x, X, ut1, u1, p1, tr1);
      res.post_bdr = CopyPost(ut1, u1, p1, tr1);
   }
   return res;
}

} // namespace mixed_system_reconstruction

TEST_CASE("Reconstruction carries a flux law's value at zero flux",
          "[MixedSystemForm][Reconstruction]")
{
   // Reported from outside, read rather than run: a law affine in the flux,
   // dual flux D(p) u + g(p), was frozen into the local problem as the
   // Jacobian D(p_h) alone. The flux rows' right-hand side stayed zero, so g
   // reached the solve and not p*, which came back a different function
   // wherever g != 0 -- not a lost order, a wrong answer. The application
   // was coil subtraction under an anisotropic operator, where the
   // remainder's flux row carries such a load.
   //
   // The twin is ShiftedFlux at c = 0 and at c != 0; see there for why the
   // two must reconstruct the same potential and trace.
   using namespace mixed_system_reconstruction;

   const bool rt = GENERATE(false, true);
   const int order = GENERATE(1, 2);
   CAPTURE(rt, order);

   Mesh mesh = Mesh::MakeCartesian2D(4, 4, Element::QUADRILATERAL);
   Vector zero(2), c(2);
   zero = 0.0;
   c(0) = 0.3;
   c(1) = -0.2;

   const auto lp = MixedSystemHybridization::LPrecType::GMRES;
   const LawPost a = SolveLaw(mesh, order, rt, zero, lp);
   const LawPost b = SolveLaw(mesh, order, rt, c, lp);

   // The premise: the discrete problem moved only its flux.
   const real_t p_scale = std::max(a.p_h.Normlinf(), real_t(1.0));
   INFO("p_h moved by " << MaxDiff(a.p_h, b.p_h));
   REQUIRE(MaxDiff(a.p_h, b.p_h) < 1e-10 * p_scale);
   REQUIRE(MaxDiff(a.X, b.X) < 1e-10 * p_scale);

   // Then the reconstruction.
   INFO("p* moved by " << MaxDiff(a.post.p_s, b.post.p_s)
        << ", trace by " << MaxDiff(a.post.tr_s, b.post.tr_s));
   REQUIRE(a.post.p_s.CheckFinite() == 0);
   REQUIRE(MaxDiff(a.post.p_s, b.post.p_s) < 1e-9 * p_scale);
   REQUIRE(MaxDiff(a.post.tr_s, b.post.tr_s) < 1e-9 * p_scale);

   // And the flux, which DID move by -c. On an L2 space with a nodal basis a
   // constant is the same value at every node, so dof by dof.
   if (!rt)
   {
      const int n = a.post.u_s.Size() / 2;
      real_t d = 0.0;
      for (int k = 0; k < 2; k++)
         for (int i = 0; i < n; i++)
         {
            d = std::max(d, std::abs(b.post.u_s(k * n + i) + c(k)
                                     - a.post.u_s(k * n + i)));
         }
      INFO("u* + c against u* at c = 0: " << d);
      REQUIRE(d < 1e-9);
   }
}

TEST_CASE("A flux law beside a flux mass form of boundary-face terms alone",
          "[MixedSystemForm][Reconstruction]")
{
   // Reported from outside, read rather than run. The law is the whole flux
   // mass, and the flux mass FORM holds only a boundary-face term -- an
   // extension's HDGExtensionIntegrator, which its doxygen puts there. The
   // reconstruction decided whether to freeze the law on the form's
   // EXISTENCE, so it took the branch that lifts the form's domain
   // integrators, lifted none, and solved a local problem with no flux mass;
   // the law was never consulted. Boundary-face terms are deliberately not
   // lifted (see "Reconstruction does not lift a boundary-face term on the
   // flux mass"), so such a form must reconstruct exactly as no form does.
   using namespace mixed_system_reconstruction;

   const int order = GENERATE(1, 2);
   CAPTURE(order);

   Mesh mesh = Mesh::MakeCartesian2D(4, 4, Element::QUADRILATERAL);
   Vector c(2);
   c(0) = 0.3;
   c(1) = -0.2;

   const LawPost r = SolveLaw(mesh, order, false, c,
                              MixedSystemHybridization::LPrecType::GMRES, true);

   INFO("the boundary-face term moved p* by "
        << MaxDiff(r.post.p_s, r.post_bdr.p_s));
   REQUIRE(r.post.p_s.CheckFinite() == 0);
   REQUIRE(r.post.p_s.Normlinf() > 0.0);
   REQUIRE(MaxDiff(r.post.ut, r.post_bdr.ut) == 0.0);
   REQUIRE(MaxDiff(r.post.u_s, r.post_bdr.u_s) == 0.0);
   REQUIRE(MaxDiff(r.post.p_s, r.post_bdr.p_s) == 0.0);
   REQUIRE(MaxDiff(r.post.tr_s, r.post_bdr.tr_s) == 0.0);
}

TEST_CASE("The LU local preconditioner takes a flux law's block gradient",
          "[MixedSystemForm][Reconstruction]")
{
   // A flux law on the block nonlinear form makes the local operator FullNL,
   // whose gradient is a BlockOperator; DenseMatrixLUSolver took only a
   // DenseMatrix and aborted, "Not a DenseMatrix operator!", at the first
   // local Newton step. Reported from outside, where differencing the
   // condensed Jacobian hit it. The two local preconditioners must agree
   // wherever both converge.
   using namespace mixed_system_reconstruction;

   const bool rt = GENERATE(false, true);
   const int order = GENERATE(1, 2);
   CAPTURE(rt, order);

   Mesh mesh = Mesh::MakeCartesian2D(4, 4, Element::QUADRILATERAL);
   Vector c(2);
   c(0) = 0.3;
   c(1) = -0.2;

   const LawPost g = SolveLaw(mesh, order, rt, c,
                              MixedSystemHybridization::LPrecType::GMRES);
   const LawPost l = SolveLaw(mesh, order, rt, c,
                              MixedSystemHybridization::LPrecType::LU);

   const real_t scale = std::max(g.X.Normlinf(), real_t(1.0));
   INFO("Newton iterations: GMRES " << g.newton_its << ", LU " << l.newton_its
        << "; trace solutions differ by " << MaxDiff(g.X, l.X));
   REQUIRE(MaxDiff(g.X, l.X) < 1e-10 * scale);
   REQUIRE(MaxDiff(g.p_h, l.p_h) < 1e-10 * scale);
   REQUIRE(std::abs(g.newton_its - l.newton_its) <= 1);
}

TEST_CASE("A frozen flux law evaluates the same from every thread",
          "[MixedSystemForm][Reconstruction][Threaded]")
{
   // FrozenDualFluxCoefficient is one instance per Reconstruct(), shared by
   // every thread of the threaded element loop. Its Eval() wrote mutable
   // scratch members and read the potential through GridFunction::GetValue(),
   // which writes the space's shared DofTransformation -- so a caller who
   // promised SetIntegratorsThreadSafe() was promising something about OUR
   // code that it could not make true. Under MFEM_THREAD_SAFE it now keeps its
   // scratch local, and so does FrozenDualFluxOffsetCoefficient beside it.
#if !defined(MFEM_USE_OPENMP) || !defined(MFEM_THREAD_SAFE)
   WARN("needs MFEM_USE_OPENMP and MFEM_THREAD_SAFE; skipped");
#else
   using namespace mixed_system_reconstruction;

   Mesh mesh = Mesh::MakeCartesian2D(16, 16, Element::QUADRILATERAL);
   const int NE = mesh.GetNE();
   L2_FECollection p_coll(2, 2);
   FiniteElementSpace fes_p(&mesh, &p_coll);
   GridFunction p(&fes_p);
   FunctionCoefficient datum(LawDatum);
   p.ProjectCoefficient(datum);

   Vector c(2);
   c(0) = 0.3;
   c(1) = -0.2;
   ShiftedFlux law(c);
   FrozenDualFluxCoefficient K(law, p);
   FrozenDualFluxOffsetCoefficient G(K);

   const IntegrationRule &ir = IntRules.Get(Geometry::SQUARE, 6);
   const int NQ = ir.GetNPoints();
   const int W = 4 + 2;   // K is 2 x 2, G is 2

   // Serial first, which also builds whatever the space builds lazily.
   Vector want(NE * NQ * W);
   {
      IsoparametricTransformation T;
      DenseMatrix k;
      Vector g;
      for (int e = 0; e < NE; e++)
      {
         mesh.GetElementTransformation(e, &T);
         for (int q = 0; q < NQ; q++)
         {
            K.Eval(k, T, ir.IntPoint(q));
            G.Eval(g, T, ir.IntPoint(q));
            real_t *w = want.GetData() + W * (q + NQ * e);
            for (int i = 0; i < 4; i++) { w[i] = k.Data()[i]; }
            w[4] = g(0);
            w[5] = g(1);
         }
      }
   }
   REQUIRE(want.Normlinf() > 0.0);

   // Then every thread at once, several rounds, so that a shared scratch
   // member is overwritten between its write and its read somewhere.
   int bad = 0;
   for (int round = 0; round < 20; round++)
   {
      Vector got(NE * NQ * W);
      #pragma omp parallel
      {
         IsoparametricTransformation T;
         DenseMatrix k;
         Vector g;
         #pragma omp for schedule(dynamic, 1)
         for (int e = 0; e < NE; e++)
         {
            mesh.GetElementTransformation(e, &T);
            for (int q = 0; q < NQ; q++)
            {
               K.Eval(k, T, ir.IntPoint(q));
               G.Eval(g, T, ir.IntPoint(q));
               real_t *w = got.GetData() + W * (q + NQ * e);
               for (int i = 0; i < 4; i++) { w[i] = k.Data()[i]; }
               w[4] = g(0);
               w[5] = g(1);
            }
         }
      }
      for (int i = 0; i < got.Size(); i++) { bad += (got(i) != want(i)); }
   }
   INFO("threads: " << omp_get_max_threads() << ", values that differ: "
        << bad);
   REQUIRE(omp_get_max_threads() > 1);
   REQUIRE(bad == 0);
#endif
}

TEST_CASE("The batched reconstruction carries a frozen law's value at zero flux",
          "[MixedSystemForm][Reconstruction][BatchedLinAlg][GPU]")
{
   // The batched route takes a frozen law's mass (the coefficient is
   // evaluated on the host into the kernel's weights), so it has to take the
   // law's value at zero flux too, or it would reconstruct the affine law the
   // way the per-element route used to; see "Reconstruction carries a flux
   // law's value at zero flux". It does so from the per-element route's own
   // integrator and rule, so the two agree to round-off.
   using mixed_system_reconstruction_batched::RelDiff;
   using namespace mixed_system_reconstruction;

   const int order = GENERATE(1, 2);
   CAPTURE(order);

   Mesh mesh = Mesh::MakeCartesian2D(4, 4, Element::QUADRILATERAL);
   Vector c(2);
   c(0) = 0.3;
   c(1) = -0.2;

   const LawPost r = SolveLaw(mesh, order, false, c,
                              MixedSystemHybridization::LPrecType::GMRES, false, true);
   REQUIRE(r.fp_taken);

   const real_t tol = 1e-11;
   CHECK(RelDiff(r.post.ut, r.post_batched.ut) < tol);
   CHECK(RelDiff(r.post.u_s, r.post_batched.u_s) < tol);
   CHECK(RelDiff(r.post.p_s, r.post_batched.p_s) < tol);
   CHECK(RelDiff(r.post.tr_s, r.post_batched.tr_s) < tol);
}

TEST_CASE("The threaded reconstruction of a frozen law is the serial one",
          "[MixedSystemForm][Reconstruction][AssemblyMode]")
{
   // The threaded per-element route reaches a frozen law through two shared
   // coefficients, FrozenDualFluxCoefficient and
   // FrozenDualFluxOffsetCoefficient, and a per-thread load integrator. The
   // coefficients are evaluated from every thread at once, so they must be
   // reentrant; see "A frozen flux law evaluates the same from every thread"
   // for the coefficients alone. This is the loop around them: the threaded
   // answer is the serial one to the bit, as for every threaded loop here.
#if !defined(MFEM_USE_OPENMP) || !defined(MFEM_THREAD_SAFE)
   WARN("needs MFEM_USE_OPENMP and MFEM_THREAD_SAFE; skipped");
#else
   using namespace mixed_system_reconstruction;

   const bool rt = GENERATE(false, true);
   const int order = GENERATE(1, 2);
   CAPTURE(rt, order, omp_get_max_threads());
   REQUIRE(omp_get_max_threads() > 1);

   Mesh mesh = Mesh::MakeCartesian2D(8, 8, Element::QUADRILATERAL);
   Vector c(2);
   c(0) = 0.3;
   c(1) = -0.2;

   const LawPost r = SolveLaw(mesh, order, rt, c,
                              MixedSystemHybridization::LPrecType::GMRES, false,
                              false, true);
   REQUIRE(r.post.p_s.Normlinf() > 0.0);
   REQUIRE(MaxDiff(r.post.ut, r.post_threaded.ut) == 0.0);
   REQUIRE(MaxDiff(r.post.u_s, r.post_threaded.u_s) == 0.0);
   REQUIRE(MaxDiff(r.post.p_s, r.post_threaded.p_s) == 0.0);
   REQUIRE(MaxDiff(r.post.tr_s, r.post_threaded.tr_s) == 0.0);
#endif
}

/**
 * @brief SetLocalRefinement() changes the reconstruction by round-off only.
 *
 * With it on, the reconstruction forms its local load in double -- by its own
 * quadrature of the total flux's divergence, its face loads and the mean
 * constraint, not by the integrators the default path calls -- and refines
 * its solve once against that load. In double precision that is round-off
 * against the default path, which is what this pins: a load formed with the
 * wrong rule, sign or orientation comes back O(1) different. What it buys is
 * a single-precision quantity (the reconstructed potential's floor, ~5e-7 of
 * itself in single at a meq box problem), which this suite cannot run.
 */
TEST_CASE("A refined reconstruction agrees with the default to round-off",
          "[MixedSystemForm][Reconstruction]")
{
   using namespace mixed_system_reconstruction;
   const int dim = GENERATE(2, 3);
   const bool simplex = GENERATE(false, true);
   const int order = GENERATE(0, 1, 2);
   CAPTURE(dim, simplex, order);

   Mesh mesh = (dim == 2)
               ? Mesh::MakeCartesian2D(4, 4, simplex ? Element::TRIANGLE
                                       : Element::QUADRILATERAL, false, 1., 1.)
               : Mesh::MakeCartesian3D(2, 2, 2, simplex ? Element::TETRAHEDRON
                                       : Element::HEXAHEDRON, 1., 1., 1.);

   const real_t td = 0.5;
   refine_local = false;
   const Post plain = Solve(mesh, order, PotForm::Linear, td);
   refine_local = true;
   const Post refined = Solve(mesh, order, PotForm::Linear, td);
   refine_local = false;

   REQUIRE(std::isfinite(refined.p_s.Normlinf()));
   // The refined path ran. The switch is turned on after the recovery, so
   // both runs reconstruct from the same fields and only the reconstruction's
   // own arithmetic can move the result; it moves the last bits. Without this
   // the comparisons below pass whether or not the switch reaches it.
   CHECK(MaxDiff(refined.p_s, plain.p_s) > 0.0);
   const auto scale = [](const Vector &v)
   { return std::max(v.Normlinf(), real_t(1.0)); };
   CHECK(MaxDiff(refined.ut, plain.ut) < 1e-11 * scale(plain.ut));
   CHECK(MaxDiff(refined.u_s, plain.u_s) < 1e-11 * scale(plain.u_s));
   CHECK(MaxDiff(refined.p_s, plain.p_s) < 1e-11 * scale(plain.p_s));
   CHECK(MaxDiff(refined.tr_s, plain.tr_s) < 1e-11 * scale(plain.tr_s));
   CHECK(refined.err_ps == MFEM_Approx(plain.err_ps, 1e-10, 1e-14));
}

/**
 * @brief SetLocalRefinement() on the batched reconstruction: the load in
 * double and the one pass, as the per-element route does them.
 *
 * The batched route forms its load again in double (HDGReconLoadDouble(),
 * held as two real_t parts), keeps the matrices before the batched
 * factorisation overwrites them, and refines once (HDGReconResidual()).
 * Neither is the per-element code, so each is pinned here: one solution,
 * reconstructed by both routes with the switch on, must agree as the routes
 * do without it, and the refined batched answer must agree with the default
 * batched one to round-off and differ from it (the refined path ran).
 */
TEST_CASE("The batched reconstruction refines as the per-element one does",
          "[MixedSystemForm][Reconstruction][BatchedLinAlg][GPU]")
{
   using namespace mixed_system_reconstruction_batched;

   const int geom = GENERATE(0, 1, 2);
   const int order = GENERATE(0, 1, 2);
   const Shape shape = GENERATE(Shape::Linear, Shape::NonlinearWithSource);
   const char *names[3] = {"triangles", "quadrilaterals", "hexahedra"};
   CAPTURE(names[geom], order, (int)shape);

   Mesh mesh = (geom == 0)
               ? Mesh::MakeCartesian2D(5, 4, Element::TRIANGLE, true, 1.0, 1.0)
               : (geom == 1)
               ? Mesh::MakeCartesian2D(5, 4, Element::QUADRILATERAL, true, 1.0, 1.0)
               : Mesh::MakeCartesian3D(2, 3, 2, Element::HEXAHEDRON);
   mesh.Transform([](const Vector &x, Vector &y)
   {
      y = x;
      y(0) += 0.11 * x(1);
      y(1) += 0.05 * x(0) * x(0);
   });

   Both plain, refined;
   SolveAndReconstruct(mesh, order, shape, plain, false);
   SolveAndReconstruct(mesh, order, shape, refined, true);
   REQUIRE(refined.ut_taken);
   REQUIRE(refined.fp_taken);

   const real_t tol = 1e-11;
   // Both routes, refined, agree.
   CHECK(RelDiff(refined.u_s[0], refined.u_s[1]) < tol);
   CHECK(RelDiff(refined.p_s[0], refined.p_s[1]) < tol);
   CHECK(RelDiff(refined.tr_s[0], refined.tr_s[1]) < tol);
   // The batched route, refined against not.
   CHECK(RelDiff(plain.u_s[1], refined.u_s[1]) < tol);
   CHECK(RelDiff(plain.p_s[1], refined.p_s[1]) < tol);
   CHECK(RelDiff(plain.tr_s[1], refined.tr_s[1]) < tol);
   Vector d(refined.p_s[1]);
   d -= plain.p_s[1];
   CHECK(d.Normlinf() > 0.0);
}

namespace mixed_system_recon_operator
{

/// A solved problem on a skewed mesh, kept alive for its forms and fields.
struct Solved
{
   Mesh mesh;
   L2_FECollection u_coll, p_coll;
   DG_Interface_FECollection t_coll;
   FiniteElementSpace fes_u, fes_p, fes_t;
   FunctionCoefficient R;
   Vector vdir;
   VectorConstantCoefficient vel;
   FunctionCoefficient g;
   MixedSystemForm mixed_system;
   Array<int> bdr, ess;
   BlockVector x;
   Vector X;

   Solved(Element::Type et, int order, bool convection)
      : mesh(Mesh::MakeCartesian2D(5, 4, et, true, 1.0, 1.0)),
        u_coll(order, 2), p_coll(order, 2), t_coll(order, 2),
        fes_u((Skew(mesh), &mesh), &u_coll, 2), fes_p(&mesh, &p_coll),
        fes_t(&mesh, &t_coll),
        R([](const Vector &xx) { return 1.0 + 0.5 * xx(0); }),
   vdir(2), vel((vdir(0) = 0.7, vdir(1) = -0.4, vdir)),
   g([](const Vector &xx) { return std::sin(2.0 * xx(0)) + xx(1); }),
   mixed_system(&fes_u, &fes_p)
   {
      mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                             R));
      MixedBilinearForm *B = mixed_system.GetFluxDivForm();
      B->AddDomainIntegrator(new VectorDivergenceIntegrator());
      B->AddInteriorFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));
      bdr.SetSize(mesh.bdr_attributes.Max());
      bdr = 1;
      B->AddBdrFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-2.0)), bdr);
      BilinearForm *M_p = mixed_system.GetPotentialMassForm();
      if (convection)
      {
         M_p->AddDomainIntegrator(new ConservativeConvectionIntegrator(vel));
      }
      M_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(R, 2.0));
      M_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(R, 2.0), bdr);
      mixed_system.GetPotentialRHS()->AddDomainIntegrator(new DomainLFIntegrator(g));

      mixed_system.EnableHybridization(&fes_t, new NormalTraceJumpIntegrator(), ess);
      mixed_system.GetHybridization()->SetEssentialBC(bdr);
      mixed_system.Assemble();

      x.Update(mixed_system.GetOffsets());
      x = 0.0;
      OperatorPtr A;
      Vector RHS;
      mixed_system.FormLinearSystem(ess, x, A, X, RHS, true);
      GSSmoother prec;
      GMRESSolver lin;
      lin.SetKDim(500);
      lin.SetMaxIter(5000);
      lin.SetRelTol(1e-14);
      lin.SetAbsTol(1e-16);
      lin.SetPreconditioner(prec);
      lin.SetOperator(*A);
      lin.Mult(RHS, X);
      REQUIRE(lin.GetConverged());
      mixed_system.RecoverFEMSolution(X, x);
   }

   static Mesh &Skew(Mesh &m)
   {
      m.Transform([](const Vector &a, Vector &b)
      {
         b = a;
         b(0) += 0.11 * a(1);
         b(1) += 0.05 * a(0) * a(0);
      });
      return m;
   }

   /// Five elements, two pairs of them neighbours.
   Array<int> List() const
   {
      Array<int> l;
      const int NE = mesh.GetNE();
      for (int z : {0, 1, NE / 2, NE / 2 + 1, NE - 1}) { l.Append(z); }
      return l;
   }
};

/// max |a - b| over @a idx (stacked [first | second] storage indices), and
/// the largest |b| there.
void Diff(const Vector &a1, const Vector &a2, const Vector &b1,
          const Vector &b2, const Array<int> &idx, real_t &d, real_t &s)
{
   d = 0.0;
   s = 0.0;
   const int n1 = a1.Size();
   for (int k : idx)
   {
      const real_t a = (k < n1) ? a1(k) : a2(k - n1);
      const real_t b = (k < n1) ? b1(k) : b2(k - n1);
      d = std::max(d, std::abs(a - b));
      s = std::max(s, std::abs(b));
   }
}

} // namespace mixed_system_recon_operator

/**
 * @brief The reconstruction restricted to a list of elements, and as an
 * explicit element-local operator with its transpose.
 *
 * ReconstructElements() must give, on the listed elements, what
 * Reconstruct() gives there. BuildReconstructionOperator()'s R x + c must
 * reproduce it at the state and, the map being affine, at another state; and
 * MultTranspose() must be the adjoint of R's linear part: <w, R a> =
 * <R^T w, a> for random a and w. The list holds two pairs of neighbours, so
 * the transpose's colouring has collisions to keep apart. With convection the
 * total flux is q + v p, affine in the state.
 */
TEST_CASE("The reconstruction restricted to elements and its transpose",
          "[MixedSystemForm][Reconstruction]")
{
   using namespace mixed_system_recon_operator;
   const auto et = GENERATE(Element::TRIANGLE, Element::QUADRILATERAL);
   const int order = GENERATE(0, 1, 2);
   const bool convection = GENERATE(false, true);
   CAPTURE(et, order, convection);

   Solved S(et, order, convection);
   const Array<int> list = S.List();

   GridFunction ut, us, ps, trs;
   S.mixed_system.Reconstruct(S.x, S.X, ut, us, ps, trs);

   // The output indices of the list, stacked [u* | p*].
   Array<int> out, vd;
   for (int z : list)
   {
      us.FESpace()->GetElementVDofs(z, vd);
      for (int v : vd) { out.Append(v >= 0 ? v : -1 - v); }
      ps.FESpace()->GetElementVDofs(z, vd);
      for (int v : vd) { out.Append(us.Size() + (v >= 0 ? v : -1 - v)); }
   }

   SECTION("restricted reconstruction")
   {
      GridFunction ut2, us2, ps2, trs2;
      S.mixed_system.ReconstructElements(S.x, S.X, list, ut2, us2, ps2, trs2);
      real_t d, s;
      Diff(us2, ps2, us, ps, out, d, s);
      REQUIRE(s > 0.0);
      CHECK(d <= 1e-14 * s);
   }

   SECTION("operator, forward and transposed")
   {
      GridFunction ut3, us3, ps3, trs3;
      MixedSystemReconstructionOperator op;
      S.mixed_system.BuildReconstructionOperator(S.x, S.X, list, ut3, us3, ps3, trs3,
                                                 op);
      REQUIRE(op.GetElements().Size() == list.Size());

      // At the state.
      Vector y_u(us.Size()), y_p(ps.Size());
      y_u = 0.0;
      y_p = 0.0;
      op.Mult(S.x, S.X, y_u, y_p);
      real_t d, s;
      Diff(y_u, y_p, us, ps, out, d, s);
      REQUIRE(s > 0.0);
      CHECK(d <= 1e-11 * s);

      // At another state: the map is affine, so R x + c is exact there too.
      BlockVector x2(S.mixed_system.GetOffsets());
      Vector X2(S.X.Size());
      for (int i = 0; i < x2.Size(); i++) { x2(i) = S.x(i) + std::sin(0.31 * i); }
      for (int i = 0; i < X2.Size(); i++) { X2(i) = S.X(i) + std::cos(0.17 * i); }
      GridFunction ut4, us4, ps4, trs4;
      S.mixed_system.Reconstruct(x2, X2, ut4, us4, ps4, trs4);
      op.Mult(x2, X2, y_u, y_p);
      Diff(y_u, y_p, us4, ps4, out, d, s);
      REQUIRE(s > 0.0);
      CHECK(d <= 1e-10 * s);

      // The transpose of the linear part: <w, R a> = <R^T w, a>.
      BlockVector a(S.mixed_system.GetOffsets()), zero(S.mixed_system.GetOffsets());
      Vector ar(S.X.Size()), zr(S.X.Size());
      for (int i = 0; i < a.Size(); i++) { a(i) = std::cos(0.7 * i + 0.2); }
      for (int i = 0; i < ar.Size(); i++) { ar(i) = std::sin(0.43 * i); }
      zero = 0.0;
      zr = 0.0;
      Vector ra_u(us.Size()), ra_p(ps.Size()), c_u(us.Size()), c_p(ps.Size());
      ra_u = 0.0;
      ra_p = 0.0;
      c_u = 0.0;
      c_p = 0.0;
      op.Mult(a, ar, ra_u, ra_p);
      op.Mult(zero, zr, c_u, c_p);
      ra_u -= c_u;
      ra_p -= c_p;
      Vector w_u(us.Size()), w_p(ps.Size());
      for (int i = 0; i < w_u.Size(); i++) { w_u(i) = std::sin(1.3 * i + 0.4); }
      for (int i = 0; i < w_p.Size(); i++) { w_p(i) = std::cos(0.9 * i); }
      real_t lhs = 0.0, lscale = 0.0;
      for (int k : out)
      {
         const real_t w = (k < us.Size()) ? w_u(k) : w_p(k - us.Size());
         const real_t r = (k < us.Size()) ? ra_u(k) : ra_p(k - us.Size());
         lhs += w * r;
         lscale += std::abs(w * r);
      }
      BlockVector g(S.mixed_system.GetOffsets());
      Vector gr(S.X.Size());
      op.MultTranspose(w_u, w_p, g, gr);
      const real_t rhs = (g * a) + (gr * ar);
      REQUIRE(lscale > 0.0);
      CHECK(std::abs(lhs - rhs) <= 1e-12 * lscale);
   }
}

namespace mixed_system_flux_law_device
{

/** The anisotropy's matrix, a(p) M(x), and the law's value at zero flux,
    g(x, p), shared by the host law and the device callable so the two are
    the same expressions. M is not symmetric and both depend on x and p, so a
    transposed K, a wrong point or a wrong potential each move the answer. */
MFEM_HOST_DEVICE inline void AnisoK(const real_t *x, real_t p, real_t *K)
{
   const real_t a = 1.0 + 0.5 * p * p;
   K[0] = a * 2.0;
   K[1] = a * (-0.1);
   K[2] = a * (0.3 + 0.2 * x[0]);
   K[3] = a * (1.0 + 0.5 * x[1]);
}

MFEM_HOST_DEVICE inline void AnisoG(const real_t *x, real_t p, real_t *g)
{
   g[0] = 0.3 * p + x[1];
   g[1] = -0.2 + 0.4 * x[0] * p;
}

/// The dual flux a(p) M(x) u + g(x, p), on the host.
class AnisoFlux : public MixedFluxFunction
{
public:
   AnisoFlux() : MixedFluxFunction(1, 2) { }

   real_t ComputeDualFlux(const Vector &state, const DenseMatrix &flux,
                          ElementTransformation &Tr,
                          DenseMatrix &dual) const override
   {
      Vector x;
      Tr.Transform(Tr.GetIntPoint(), x);
      real_t K[4], g[2];
      AnisoK(x.GetData(), state(0), K);
      AnisoG(x.GetData(), state(0), g);
      dual.SetSize(1, 2);
      for (int i = 0; i < 2; i++)
      {
         dual(0, i) = K[i] * flux(0, 0) + K[i + 2] * flux(0, 1) + g[i];
      }
      return K[0];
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
      const real_t p = state(0);
      real_t K[4];
      AnisoK(x.GetData(), p, K);
      J_F.SetSize(2);
      for (int k = 0; k < 2; k++)
         for (int l = 0; l < 2; l++) { J_F(k, l) = K[k + 2 * l]; }
      // d/dp: a'(p) M u + dg/dp, a' = p.
      const real_t a = 1.0 + 0.5 * p * p;
      J_u.SetSize(2, 1);
      for (int i = 0; i < 2; i++)
      {
         J_u(i, 0) = (p / a) * (K[i] * flux(0, 0) + K[i + 2] * flux(0, 1));
      }
      J_u(0, 0) += 0.3;
      J_u(1, 0) += 0.4 * x(0);
   }
};

real_t Datum(const Vector &x) { return x(0) * x(1) + 0.5; }
real_t Source(const Vector &x) { return 1.0 + x(0); }

/// The four reconstructed fields, copied.
struct Fields
{
   Vector ut, u, p, tr;
};

Fields Copy(const GridFunction &ut, const GridFunction &u,
            const GridFunction &p, const GridFunction &tr)
{
   Fields f;
   f.ut = ut;
   f.u = u;
   f.p = p;
   f.tr = tr;
   for (Vector *v : {&f.ut, &f.u, &f.p, &f.tr}) { v->HostRead(); }
   return f;
}

real_t MaxRel(const Fields &a, const Fields &b)
{
   using mixed_system_reconstruction_batched::RelDiff;
   return std::max(std::max(RelDiff(a.ut, b.ut), RelDiff(a.u, b.u)),
                   std::max(RelDiff(a.p, b.p), RelDiff(a.tr, b.tr)));
}

bool Bitwise(const Fields &a, const Fields &b)
{
   auto same = [](const Vector &x, const Vector &y)
   {
      if (x.Size() != y.Size()) { return false; }
      for (int i = 0; i < x.Size(); i++) { if (x(i) != y(i)) { return false; } }
      return true;
   };
   return same(a.ut, b.ut) && same(a.u, b.u) && same(a.p, b.p)
          && same(a.tr, b.tr);
}

} // namespace mixed_system_flux_law_device

TEST_CASE("The batched reconstruction takes a frozen flux law from the "
          "caller's device callable",
          "[MixedSystemForm][Reconstruction][BatchedLinAlg][GPU]")
{
   // meq's request (3): the frozen law's two tables -- K, the Jacobian in the
   // flux at zero flux, and g, the value there -- from a device callable at
   // the flux mass's points, in place of FrozenDualFluxCoefficient and
   // FrozenDualFluxOffsetCoefficient per point on the host. The same law
   // written both ways must reconstruct the same fields; the per-element
   // route ignores the callable; and the callable's tables reach the answer.
   using namespace mixed_system_flux_law_device;

   const bool tri = GENERATE(false, true);
   const bool nodes = GENERATE(false, true);
   const int order = GENERATE(1, 2);
   CAPTURE(tri, nodes, order);

   Mesh mesh = Mesh::MakeCartesian2D(4, 4, tri ? Element::TRIANGLE
                                     : Element::QUADRILATERAL, true);
   if (nodes)
   {
      mesh.SetCurvature(2);
      mesh.Transform([](const Vector &x, Vector &y)
      {
         y = x;
         y(0) += 0.05 * std::sin(M_PI * x(1)) * x(0) * (1.0 - x(0));
         y(1) += 0.04 * std::sin(M_PI * x(0)) * x(1) * (1.0 - x(1));
      });
   }
   const int dim = 2;
   L2_FECollection u_coll(order, dim), p_coll(order, dim);
   DG_Interface_FECollection t_coll(order, dim);
   FiniteElementSpace fes_u(&mesh, &u_coll, dim);
   FiniteElementSpace fes_p(&mesh, &p_coll);
   FiniteElementSpace fes_t(&mesh, &t_coll);

   AnisoFlux law;
   ConstantCoefficient one(1.0);
   FunctionCoefficient datum(Datum), source(Source);
   Array<int> bdr(mesh.bdr_attributes.Max());
   bdr = 1;

   MixedSystemForm mixed_system(&fes_u, &fes_p);
   mixed_system.GetBlockNonlinearForm()->AddDomainIntegrator(
      new MixedConductionNLFIntegrator(law));
   const real_t td = 2.0 * mesh.GetElementSize(0);
   MixedBilinearForm *B = mixed_system.GetFluxDivForm();
   B->AddDomainIntegrator(new VectorDivergenceIntegrator);
   B->AddInteriorFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.)));
   B->AddBdrFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-2.)), bdr);
   mixed_system.GetPotentialMassForm()->AddInteriorFaceIntegrator(
      new HDGDiffusionIntegrator(one, td));
   mixed_system.GetPotentialMassForm()->AddBdrFaceIntegrator(
      new HDGDiffusionIntegrator(one, td), bdr);
   mixed_system.GetPotentialRHS()->AddDomainIntegrator(new DomainLFIntegrator(
                                                          source));

   Array<int> ess;
   mixed_system.EnableHybridization(&fes_t, new NormalTraceJumpIntegrator, ess);
   MixedSystemHybridization *dh = mixed_system.GetHybridization();
   dh->SetEssentialBC(bdr);
   mixed_system.Assemble();
   dh->SetLocalNLSolver(MixedSystemHybridization::LSsolveType::Newton, 100, 1e-14,
                        1e-16, -1);
   dh->SetLocalNLPreconditioner(MixedSystemHybridization::LPrecType::GMRES);

   BlockVector x(mixed_system.GetOffsets());
   x = 0.0;
   OperatorPtr op;
   Vector X, RHS;
   {
      GridFunction tr0(&fes_t);
      tr0 = 0.0;
      tr0.ProjectBdrCoefficient(datum, bdr);
      X = tr0;
   }
   mixed_system.FormLinearSystem(ess, x, op, X, RHS, true);

   GSSmoother prec;
   GMRESSolver lin;
   lin.SetKDim(500);
   lin.SetMaxIter(5000);
   lin.SetRelTol(1e-14);
   lin.SetAbsTol(0.0);
   lin.SetPreconditioner(prec);
   NewtonSolver newton;
   newton.SetSolver(lin);
   newton.SetOperator(*op);
   newton.SetRelTol(1e-12);
   newton.SetAbsTol(1e-14);
   newton.SetMaxIter(50);
   newton.SetPrintLevel(-1);
   newton.Mult(RHS, X);
   REQUIRE(newton.GetConverged());
   mixed_system.RecoverFEMSolution(X, x);

   auto device_law = [] MFEM_HOST_DEVICE (int, int, const real_t *xq,
                                          real_t p, real_t *K, real_t *g)
   {
      AnisoK(xq, p, K);
      AnisoG(xq, p, g);
   };

   // The per-element route, the reference; then the batched one, the law on
   // the host and from the callable.
   GridFunction ut0, u0, p0, tr0;
   mixed_system.Reconstruct(x, X, ut0, u0, p0, tr0);
   const Fields serial = Copy(ut0, u0, p0, tr0);
   {
      GridFunction ut1, u1, p1, tr1;
      REQUIRE_FALSE(mixed_system.Reconstruct(x, X, ut1, u1, p1, tr1, device_law));
      // Ignored there, to the bit.
      CHECK(Bitwise(serial, Copy(ut1, u1, p1, tr1)));
   }

   dh->SetAssemblyMode(MixedSystemHybridization::AssemblyMode::Batched);
   GridFunction ut2, u2, p2, tr2;
   mixed_system.Reconstruct(x, X, ut2, u2, p2, tr2);
   REQUIRE(mixed_system.CanBatchReconstruction(ut2, u2, p2, tr2));
   const Fields host = Copy(ut2, u2, p2, tr2);

   GridFunction ut3, u3, p3, tr3;
   REQUIRE(mixed_system.Reconstruct(x, X, ut3, u3, p3, tr3, device_law));
   REQUIRE(mixed_system.CanBatchReconstruction(ut3, u3, p3, tr3));
   const Fields dev = Copy(ut3, u3, p3, tr3);

   INFO("host law against the per-element route " << MaxRel(serial, host)
        << ", callable against the host law " << MaxRel(host, dev));
   CHECK(MaxRel(serial, host) < 1e-11);
   CHECK(MaxRel(host, dev) < 1e-12);

   // The controls: each table reaches the answer.
   {
      GridFunction ut4, u4, p4, tr4;
      REQUIRE(mixed_system.Reconstruct(x, X, ut4, u4, p4, tr4,
                                       [] MFEM_HOST_DEVICE (int, int, const real_t *xq,
                                                            real_t p, real_t *K, real_t *g)
      {
         AnisoK(xq, p, K);
         K[2] *= 1.5;
         AnisoG(xq, p, g);
      }));
      const real_t d = MaxRel(dev, Copy(ut4, u4, p4, tr4));
      INFO("K's (0, 1) entry scaled moves the fields by " << d);
      CHECK(d > 1e-4);
   }
   {
      GridFunction ut5, u5, p5, tr5;
      REQUIRE(mixed_system.Reconstruct(x, X, ut5, u5, p5, tr5,
                                       [] MFEM_HOST_DEVICE (int, int, const real_t *xq,
                                                            real_t p, real_t *K, real_t *)
      {
         AnisoK(xq, p, K);
      }));
      const real_t d = MaxRel(dev, Copy(ut5, u5, p5, tr5));
      INFO("g dropped moves the fields by " << d);
      CHECK(d > 1e-4);
   }
   dh->SetAssemblyMode(MixedSystemHybridization::AssemblyMode::Serial);
}

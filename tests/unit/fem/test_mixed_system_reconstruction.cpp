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
/// @a ceiling, when positive, builds the constraint space at THAT degree and
/// states every face's degree as @a order through SetTraceOrders() -- the
/// `p`-adaptive shape with nothing actually refined. The discrete problem is
/// then provably the uniform one, so every reconstructed field must match.
Post Solve(Mesh &mesh, int order, PotForm pot, real_t td,
           real_t bdr_flux_mass = 0.0, int ceiling = -1)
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
   DG_Interface_FECollection trace_coll((ceiling > 0) ? ceiling : order, dim);
   FiniteElementSpace fes_t(&mesh, &trace_coll);
   mixed_system.EnableHybridization(&fes_t, new NormalTraceJumpIntegrator(), ess);
   if (ceiling > 0)
   {
      Array<int> face_order(mesh.GetNumFaces());
      face_order = order;
      mixed_system.GetHybridization()->SetTraceOrders(face_order);
   }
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

TEST_CASE("Reconstruction runs under a constrained trace and is the coarse one",
          "[MixedSystemForm][Reconstruction][PAdapt]")
{
   using namespace mixed_system_reconstruction;

   /* This aborted before the fix, and the recorded reason for the refusal was
      wrong three ways over.

      `convdiff --p-refine --reconstruct` died in DenseMatrixInverse::Factor
      with "DenseMatrix is not square". It was written up as MixedSystemForm's six
      direct reads of the trace space, and as the local problem not tolerating
      faces of different degrees. A backtrace puts the abort in
      MixedSystemHybridization::ReconstructTotalFlux instead; that routine never sees
      a per-face degree, TraceFE() being the CEILING's element for every face;
      and it fired with every face at ONE degree, which is what this case sets.

      What it was: MixedSystemForm::ReconstructTotalFlux() sized the total flux space
      from the FLUX collection's order where it has to match the TRACE's. The
      two agree whenever the constraint space is built at the element order,
      which was every configuration in this tree until a ceiling existed.

      **What this case asserts, and what it deliberately does NOT.** The
      constrained ceiling system IS the coarse system, so the DIRECT solution
      must be unchanged, and that is the assertion. The RECONSTRUCTION's own
      output is not: its local problem is built from the constraint space's
      collection -- `ReconstructFluxAndPot()` clones it one degree up for the
      enriched trace, and the total flux now follows the trace too -- so a
      higher ceiling makes it a genuinely richer postprocessing of the same
      discrete solution.

      That was measured before it was believed, holding the discrete problem
      fixed and moving only the ceiling (`convdiff -o 2 -rec -pref n
      -prefx 0.0 -nx 8`): the primary flux error is 5.13313e-04 at every
      ceiling against the uniform arm's 5.13312e-04, while the postprocessed
      potential goes 3.507e-05 (no ceiling), 3.503e-05, 3.132e-05, 2.363e-05
      as the ceiling rises by one, two and three. So the first draft of this
      case, which required the reconstructed fields to match, was asserting
      something untrue -- they differ by 3.9e-03 -- and it is recorded here
      rather than quietly relaxed. **A p-adaptive caller choosing a ceiling
      for the TRACE is also choosing the reconstruction's richness**, which
      nothing had said. */
   const int order = GENERATE(1, 2);
   CAPTURE(order);

   Mesh mesh = Mesh::MakeCartesian2D(3, 3, Element::QUADRILATERAL, false,
                                     1.0, 1.0);

   const Post a = Solve(mesh, order, PotForm::Linear, 1.0);
   const Post b = Solve(mesh, order, PotForm::Linear, 1.0, 0.0, order + 1);

   // It ran at all, and the enriched spaces really did grow -- without this
   // the case would pass against a ceiling that was silently ignored.
   INFO("uniform ut " << a.ut.Size() << ", constrained ut " << b.ut.Size());
   REQUIRE(b.ut.Size() > a.ut.Size());

   // The discrete problem is untouched: this is the coarse system.
   REQUIRE(b.err_p == MFEM_Approx(a.err_p));

   // And the reconstruction is a different, richer postprocessing of it.
   REQUIRE(MaxDiff(a.u_s, b.u_s) > 1e-6);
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
                 bool bdr_mass_after = false)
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

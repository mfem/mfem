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
#include "catch.hpp"
#include "unit_tests.hpp"

using namespace mfem;

namespace blocknonlinearform
{
real_t rf0(const Vector &coords)
{
   real_t x = coords(0);
   real_t y = coords(1);
   real_t z = coords(2);

   real_t p = std::sqrt(x * x + y * y + z * z);
   real_t rez = 0.0;
   if (p < 1.0)
   {
      rez = 1.0;
   }
   return rez;
}

real_t uf0(const Vector &coords)
{
   real_t x = coords(0);
   real_t y = coords(1);
   real_t z = coords(2);

   real_t p = std::sqrt(x * x + y * y + z * z);
   real_t rez = 0.0;
   if (p < 1.5)
   {
      rez = 1;
   }
   return rez;
}

class CExample : public BlockNonlinearFormIntegrator
{
private:
public:
   CExample() {}
   ~CExample() override {}

   real_t GetElementEnergy(const Array<const FiniteElement *> &el,
                           ElementTransformation &trans,
                           const Array<const Vector *> &elfun) override
   {
      real_t energy = 0;
      int dof_u = el[0]->GetDof();
      int dof_r = el[1]->GetDof();

      const IntegrationRule *ir = NULL;
      int order = el[0]->GetOrder() + el[1]->GetOrder() + 1;
      ir = &IntRules.Get(el[0]->GetGeomType(), order);
      Vector shaperr(dof_r); // densities
      Vector shaperu(dof_u); // prime field

      real_t w;
      real_t c1, c2;
      for (int i = 0; i < ir->GetNPoints(); i++)
      {
         const IntegrationPoint &ip = ir->IntPoint(i);
         trans.SetIntPoint(&ip);
         w = trans.Weight();
         w = ip.weight * w;
         el[0]->CalcPhysShape(trans, shaperu);
         el[1]->CalcPhysShape(trans, shaperr);

         c1 = shaperr * (*elfun[1]);
         c2 = shaperu * (*elfun[0]);

         energy = energy + w * c1 * c2;
      }

      return energy;
   }
};

// GradientIntegrator implemented as a BlockNonlinearFormIntegrator: reads only
// space 0 (scalar u) and writes only space 1 (vector v), r = (grad u, v)
class MixedExample : public BlockNonlinearFormIntegrator
{
private:
   GradientIntegrator grad;
   DenseMatrix elmat;
public:
   void AssembleElementVector(const Array<const FiniteElement *> &el,
                              ElementTransformation &trans,
                              const Array<const Vector *> &elfun,
                              const Array<Vector *> &elvec) override
   {
      grad.AssembleElementMatrix2(*el[0], *el[1], trans, elmat);
      elvec[1]->SetSize(elmat.Height());
      elmat.Mult(*elfun[0], *elvec[1]);
   }

   void AssemblePA(const Array<const FiniteElementSpace*> &fes) override
   {
      grad.AssemblePA(*fes[0], *fes[1]);
   }

   void AddMultPA(const MultiVector &x, MultiVector &y) const override
   {
      if (x[0].Size() > 0 && y[1].Size() > 0) { grad.AddMultPA(x[0], y[1]); }
   }
};

// DGTraceIntegrator implemented as a BlockNonlinearFormIntegrator on interior
// or boundary faces: reads only space 0 and writes only space 2, where space 2
// is the same as space 0
class DGTraceExample : public BlockNonlinearFormIntegrator
{
private:
   VectorConstantCoefficient velocity;
   DGTraceIntegrator dg;
   DenseMatrix elmat;
public:
   DGTraceExample(const Vector &v) : velocity(v), dg(velocity, 1.0, 0.5) {}

   void AssembleFaceVector(const Array<const FiniteElement *> &el1,
                           const Array<const FiniteElement *> &el2,
                           FaceElementTransformations &Tr,
                           const Array<const Vector *> &elfun,
                           const Array<Vector *> &elvect) override
   {
      dg.AssembleFaceMatrix(*el1[0], *el2[0], Tr, elmat);
      elvect[2]->SetSize(elmat.Height());
      elmat.Mult(*elfun[0], *elvect[2]);
   }

   void AssemblePAInteriorFaces(
      const Array<const FiniteElementSpace*> &fes) override
   {
      dg.AssemblePAInteriorFaces(*fes[0]);
   }

   void AssemblePABoundaryFaces(
      const Array<const FiniteElementSpace*> &fes) override
   {
      dg.AssemblePABoundaryFaces(*fes[0]);
   }

   void AddMultPA(const MultiVector &x, MultiVector &y) const override
   {
      if (x[0].Size() > 0 && y[2].Size() > 0) { dg.AddMultPA(x[0], y[2]); }
   }
};

TEST_CASE("BlockNonlinearForm MultMV",
          "[BlockNonlinearForm]")
{
   const bool nonconforming = GENERATE(false, true);
   const bool with_bc = GENERATE(false, true);
   CAPTURE(nonconforming, with_bc);

   Mesh mesh = Mesh::MakeCartesian2D(4, 4, Element::QUADRILATERAL, true);
   if (nonconforming)
   {
      mesh.EnsureNCMesh();
      Array<int> refs({0, 5, 10});
      mesh.GeneralRefinement(refs);
   }
   const int dim = mesh.Dimension();

   H1_FECollection ufec(2, dim);
   H1_FECollection vfec(1, dim);
   FiniteElementSpace ufes(&mesh, &ufec);
   FiniteElementSpace vfes(&mesh, &vfec, dim);

   Array<FiniteElementSpace *> fes({&ufes, &vfes});
   BlockNonlinearForm form(fes);
   form.AddDomainIntegrator(new MixedExample);

   // Essential b.c. only on the output space
   Array<int> no_bdr(mesh.bdr_attributes.Max());
   no_bdr = 0;
   Array<int> ess_bdr(no_bdr);
   ess_bdr[0] = 1;
   Array<Array<int> *> bdr({&no_bdr, with_bc ? &ess_bdr : &no_bdr});
   Array<Vector *> rhs(2);
   rhs = nullptr;
   form.SetEssentialBC(bdr, rhs);

   Array<int> ess_tdofs;
   vfes.GetEssentialTrueDofs(*bdr[1], ess_tdofs);

   GridFunction u_gf(&ufes);
   FunctionCoefficient u_coeff([](const Vector &x)
   {
      return 1.0 + x(0) * x(1) + x(0) * x(0);
   });
   u_gf.ProjectCoefficient(u_coeff);
   u_gf.SetTrueVector();

   // Reference: the full block Mult, with a zero dummy input for space 1
   BlockVector x_full(form.GetBlockTrueOffsets());
   BlockVector y_full(form.GetBlockTrueOffsets());
   x_full.GetBlock(0) = u_gf.GetTrueVector();
   x_full.GetBlock(1) = 0.0;
   form.Mult(x_full, y_full);
   const Vector &ref_y = y_full.GetBlock(1);
   REQUIRE(ref_y.Normlinf() > 0.0);

   Vector r(vfes.GetTrueVSize());

   MultiVector x(2), y(2);
   x.MakeRef(0, u_gf.GetTrueVector());
   y.MakeRef(1, r);
   // Do not set x[1], y[0]
   form.MultMV(x, y);

   for (int d : ess_tdofs)
   {
      REQUIRE(r(d) == 0.0);
   }
   r -= ref_y;
   REQUIRE(r.Normlinf() == MFEM_Approx(0.0));
}

TEST_CASE("BlockNonlinearForm PA Mult",
          "[BlockNonlinearForm][PartialAssembly]")
{
   // Compare legacy against PA computation, with domain, interior face, and
   // boundary face integrators in the same form

   Mesh mesh = Mesh::MakeCartesian2D(4, 4, Element::QUADRILATERAL, true);
   const int dim = mesh.Dimension();

   L2_FECollection dfec(1, dim, BasisType::GaussLobatto);
   H1_FECollection vfec(1, dim);
   FiniteElementSpace dfes(&mesh, &dfec);
   FiniteElementSpace vfes(&mesh, &vfec, dim);
   Array<FiniteElementSpace *> fes({&dfes, &vfes, &dfes});

   Vector velocity({1.0, 2.0});
   Array<int> bdr_marker(mesh.bdr_attributes.Max());
   bdr_marker = 0;
   bdr_marker[1] = 1; // bdr ensures nonzero contribution for DGTraceExample

   BlockNonlinearForm form_legacy(fes), form_pa(fes);
   form_pa.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   for (BlockNonlinearForm *form : {&form_legacy, &form_pa})
   {
      form->AddDomainIntegrator(new MixedExample);
      form->AddInteriorFaceIntegrator(new DGTraceExample(velocity));
      form->AddBdrFaceIntegrator(new DGTraceExample(velocity), bdr_marker);
   }
   form_pa.Setup();

   const Array<int> &offsets = form_legacy.GetBlockTrueOffsets();
   BlockVector x(offsets), y_legacy(offsets), y_pa(offsets);
   x.Randomize();

   // Full Mult
   form_legacy.Mult(x, y_legacy);
   form_pa.Mult(x, y_pa);
   REQUIRE(y_legacy.Normlinf() > 0.0);
   REQUIRE(y_pa.Normlinf() > 0.0);
   y_pa -= y_legacy;
   REQUIRE(y_pa.Normlinf() == MFEM_Approx(0.0));

   // MultMV with only input block 0 given, and all output blocks requested
   MultiVector x_mv(3), y_mv_legacy(3), y_mv_pa(3);
   x_mv.MakeRef(0, static_cast<const Vector &>(x.GetBlock(0)));
   for (int s = 0; s < 3; s++)
   {
      y_mv_legacy.MakeRef(s, y_legacy.GetBlock(s));
      y_mv_pa.MakeRef(s, y_pa.GetBlock(s));
   }
   form_legacy.MultMV(x_mv, y_mv_legacy);
   form_pa.MultMV(x_mv, y_mv_pa);
   REQUIRE(y_legacy.Normlinf() > 0.0);
   REQUIRE(y_pa.Normlinf() > 0.0);
   y_pa -= y_legacy;
   REQUIRE(y_pa.Normlinf() == MFEM_Approx(0.0));
}

#ifdef MFEM_USE_MPI
TEST_CASE("ParBlockNonlinearForm",
          "[Parallel], [ParBlockNonlinearForm], [GetEnergy]")
{
   int num_procs;
   MPI_Comm_size(MPI_COMM_WORLD, &num_procs);

   int my_rank;
   MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);

   FunctionCoefficient u0_coef(uf0);
   FunctionCoefficient r0_coef(rf0);

   for (int type = (int) Element::TETRAHEDRON;
        type <= (int) Element::WEDGE;
        type++)
   {
      int n = 4;
      Mesh mesh = Mesh::MakeCartesian3D(
                     n, n, n, (Element::Type) type, 2.0, 2.0, 2.0);
      int dim = mesh.Dimension();
      ParMesh *pmesh = new ParMesh(MPI_COMM_WORLD, mesh);
      mesh.Clear();
      pmesh->UniformRefinement();
      int uorder = 3;
      int rorder = 2;
      H1_FECollection ufec(uorder, dim);
      H1_FECollection rfec(rorder, dim);

      ParFiniteElementSpace ufes(pmesh, &ufec);
      ParFiniteElementSpace rfes(pmesh, &rfec);

      Array<ParFiniteElementSpace *> fes(2);
      fes[0] = &ufes;
      fes[1] = &rfes;

      Array<int> block_trueOffsets(3);
      block_trueOffsets[0] = 0;
      block_trueOffsets[1] = ufes.TrueVSize();
      block_trueOffsets[2] = rfes.TrueVSize();
      block_trueOffsets.PartialSum();

      ParGridFunction u_gf(&ufes);
      ParGridFunction r_gf(&rfes);

      FunctionCoefficient u0_coeff(uf0);
      FunctionCoefficient r0_coeff(rf0);

      u_gf.ProjectCoefficient(u0_coeff);
      r_gf.ProjectCoefficient(r0_coeff);

      BlockVector x(block_trueOffsets);

      u_gf.GetTrueDofs(x.GetBlock(0));
      r_gf.GetTrueDofs(x.GetBlock(1));

      ParBlockNonlinearForm *nf = new ParBlockNonlinearForm(fes);
      nf->AddDomainIntegrator(new CExample());

      // Compute the energy: integral over 1/8 sphere = Pi*1*1*1/6
      real_t A4 = nf->GetEnergy(x);

      mfem::out << "Rank " << my_rank
                << ": ParBlockNonlinearForm::GetEnergy = " << A4
                << ", expected = " << M_PI / 6.0
                << ", diff = " << (A4 - M_PI / 6.0)
                << std::endl;

      REQUIRE(fabs(A4 - M_PI / 6.0) < 1e-2);

      delete nf;
      delete pmesh;
   }
}

// DGDiffusionIntegrator implemented as a BlockNonlinearFormIntegrator on
// interior faces: reads and writes only space 0
class FaceExample : public BlockNonlinearFormIntegrator
{
private:
   DGDiffusionIntegrator dg;
   DenseMatrix elmat;
public:
   FaceExample() : dg(-1.0, 1.0) {}

   void AssembleFaceVector(const Array<const FiniteElement *> &el1,
                           const Array<const FiniteElement *> &el2,
                           FaceElementTransformations &Tr,
                           const Array<const Vector *> &elfun,
                           const Array<Vector *> &elvect) override
   {
      dg.AssembleFaceMatrix(*el1[0], *el2[0], Tr, elmat);
      elvect[0]->SetSize(elmat.Height());
      elmat.Mult(*elfun[0], *elvect[0]);
   }
};

TEST_CASE("ParBlockNonlinearForm MultMV",
          "[Parallel], [ParBlockNonlinearForm]")
{
   const bool nonconforming = GENERATE(false, true);
   const bool with_bc = GENERATE(false, true);
   CAPTURE(nonconforming, with_bc);

   Mesh mesh = Mesh::MakeCartesian2D(4, 4, Element::QUADRILATERAL, true);
   if (nonconforming)
   {
      mesh.EnsureNCMesh();
      Array<int> refs({0, 5, 10});
      mesh.GeneralRefinement(refs);
   }
   ParMesh pmesh(MPI_COMM_WORLD, mesh);
   mesh.Clear();
   const int dim = pmesh.Dimension();

   H1_FECollection ufec(2, dim);
   H1_FECollection vfec(1, dim);
   ParFiniteElementSpace ufes(&pmesh, &ufec);
   ParFiniteElementSpace vfes(&pmesh, &vfec, dim);
   Array<ParFiniteElementSpace *> fes({&ufes, &vfes});

   ParGridFunction u_gf(&ufes);
   FunctionCoefficient u_coeff([](const Vector &x)
   {
      return 1.0 + x(0) * x(1) + x(0) * x(0);
   });
   u_gf.ProjectCoefficient(u_coeff);
   u_gf.SetTrueVector();

   MultiVector x(2), y(2);
   x.MakeRef(0, u_gf.GetTrueVector());

   SECTION("Domain integrator, input in space 0, output in space 1")
   {
      ParBlockNonlinearForm form(fes);
      form.AddDomainIntegrator(new MixedExample);

      // Essential b.c. only on the output space
      Array<int> no_bdr(pmesh.bdr_attributes.Max());
      no_bdr = 0;
      Array<int> ess_bdr(no_bdr);
      ess_bdr[0] = 1;
      Array<Array<int> *> bdr({&no_bdr, with_bc ? &ess_bdr : &no_bdr});
      Array<Vector *> rhs(2);
      rhs = nullptr;
      form.SetEssentialBC(bdr, rhs);

      Array<int> ess_tdofs;
      vfes.GetEssentialTrueDofs(*bdr[1], ess_tdofs);

      // Reference: the full block Mult, with a zero dummy input for space 1
      BlockVector x_full(form.GetBlockTrueOffsets());
      BlockVector y_full(form.GetBlockTrueOffsets());
      x_full.GetBlock(0) = u_gf.GetTrueVector();
      x_full.GetBlock(1) = 0.0;
      form.Mult(x_full, y_full);
      const Vector &ref_y = y_full.GetBlock(1);
      REQUIRE(ParNormlp(ref_y, infinity(), MPI_COMM_WORLD) > 0.0);

      Vector r(vfes.GetTrueVSize());
      y.MakeRef(1, r);
      form.MultMV(x, y);

      for (int d : ess_tdofs)
      {
         REQUIRE(r(d) == 0.0);
      }
      r -= ref_y;
      REQUIRE(r.Normlinf() == MFEM_Approx(0.0));
   }

   SECTION("Interior face integrator, input and output only in space 0")
   {
      // Discontinuous space 0, otherwise the face terms cancel out
      L2_FECollection dfec(1, dim);
      ParFiniteElementSpace dfes(&pmesh, &dfec);
      Array<ParFiniteElementSpace *> dg_fes({&dfes, &vfes});

      ParGridFunction d_gf(&dfes);
      d_gf.ProjectCoefficient(u_coeff);
      d_gf.SetTrueVector();

      ParBlockNonlinearForm form(dg_fes);
      form.AddInteriorFaceIntegrator(new FaceExample);

      // Reference: the full block Mult, with a zero dummy input for space 1
      BlockVector x_full(form.GetBlockTrueOffsets());
      BlockVector y_full(form.GetBlockTrueOffsets());
      x_full.GetBlock(0) = d_gf.GetTrueVector();
      x_full.GetBlock(1) = 0.0;
      form.Mult(x_full, y_full);
      const Vector &ref_y = y_full.GetBlock(0);
      REQUIRE(ParNormlp(ref_y, infinity(), MPI_COMM_WORLD) > 0.0);

      Vector r(dfes.GetTrueVSize());
      x.MakeRef(0, d_gf.GetTrueVector());
      y.MakeRef(0, r);
      form.MultMV(x, y);

      r -= ref_y;
      REQUIRE(r.Normlinf() == MFEM_Approx(0.0));
   }
}

TEST_CASE("ParBlockNonlinearForm PA Mult",
          "[Parallel], [ParBlockNonlinearForm], [PartialAssembly]")
{
   // Compare legacy against PA computation, with domain, interior face, and
   // boundary face integrators in the same form

   Mesh mesh = Mesh::MakeCartesian2D(4, 4, Element::QUADRILATERAL, true);
   ParMesh pmesh(MPI_COMM_WORLD, mesh);
   mesh.Clear();
   const int dim = pmesh.Dimension();

   L2_FECollection dfec(1, dim, BasisType::GaussLobatto);
   H1_FECollection vfec(1, dim);
   ParFiniteElementSpace dfes(&pmesh, &dfec);
   ParFiniteElementSpace vfes(&pmesh, &vfec, dim);
   Array<ParFiniteElementSpace *> fes({&dfes, &vfes, &dfes});

   Vector velocity({1.0, 2.0});
   Array<int> bdr_marker(pmesh.bdr_attributes.Max());
   bdr_marker = 0;
   bdr_marker[1] = 1; // bdr ensures nonzero contribution for DGTraceExample

   ParBlockNonlinearForm form_legacy(fes), form_pa(fes);
   form_pa.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   for (ParBlockNonlinearForm *form : {&form_legacy, &form_pa})
   {
      form->AddDomainIntegrator(new MixedExample);
      form->AddInteriorFaceIntegrator(new DGTraceExample(velocity));
      form->AddBdrFaceIntegrator(new DGTraceExample(velocity), bdr_marker);
   }
   form_pa.Setup();

   const Array<int> &offsets = form_legacy.GetBlockTrueOffsets();
   BlockVector x(offsets), y_legacy(offsets), y_pa(offsets);
   x.Randomize();

   // Full Mult
   form_legacy.Mult(x, y_legacy);
   form_pa.Mult(x, y_pa);
   REQUIRE(y_legacy.Normlinf() > 0.0);
   REQUIRE(y_pa.Normlinf() > 0.0);
   y_pa -= y_legacy;
   REQUIRE(y_pa.Normlinf() == MFEM_Approx(0.0));

   // MultMV with only input block 0 given, and all output blocks requested
   MultiVector x_mv(3), y_mv_legacy(3), y_mv_pa(3);
   x_mv.MakeRef(0, static_cast<const Vector &>(x.GetBlock(0)));
   for (int s = 0; s < 3; s++)
   {
      y_mv_legacy.MakeRef(s, y_legacy.GetBlock(s));
      y_mv_pa.MakeRef(s, y_pa.GetBlock(s));
   }
   form_legacy.MultMV(x_mv, y_mv_legacy);
   form_pa.MultMV(x_mv, y_mv_pa);
   REQUIRE(y_legacy.Normlinf() > 0.0);
   REQUIRE(y_pa.Normlinf() > 0.0);
   y_pa -= y_legacy;
   REQUIRE(y_pa.Normlinf() == MFEM_Approx(0.0));
}
#endif

} // namespace blocknonlinearform

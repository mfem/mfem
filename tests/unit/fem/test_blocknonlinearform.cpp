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

/// Number of dofs of @a el1, plus those of @a el2 on an interior face.
int FaceDofs(const FiniteElement &el1, const FiniteElement &el2,
             const FaceElementTransformations &Tr)
{
   return el1.GetDof() + (Tr.Elem2No >= 0 ? el2.GetDof() : 0);
}

/// Shape functions of both elements of a face at the current integration
/// point, stacked as [el1; el2] (el1 only on a boundary face).
void FaceShape(const FiniteElement &el1, const FiniteElement &el2,
               FaceElementTransformations &Tr, Vector &shape)
{
   const int n1 = el1.GetDof();
   shape.SetSize(FaceDofs(el1, el2, Tr));
   Vector shape1(shape.GetData(), n1);
   el1.CalcShape(Tr.GetElement1IntPoint(), shape1);
   if (shape.Size() > n1)
   {
      Vector shape2(shape.GetData() + n1, shape.Size() - n1);
      el2.CalcShape(Tr.GetElement2IntPoint(), shape2);
   }
}

/// Gradient-only integrator on two scalar fields (u,p) with state-dependent
/// blocks: (0,0) = 3u^2, (0,1) = u, (1,0) = p, (1,1) = 1 (all times mass). On
/// a face, u, p and the shape functions are the sums over the two elements of
/// the face. It honors the block mask and counts how often each block was
/// computed.
class MaskedExample : public BlockNonlinearFormIntegrator
{
public:
   Array2D<int> computed;

   MaskedExample() : computed(2, 2) { computed = 0; }

   void AssembleElementGrad(const Array<const FiniteElement *> &el,
                            ElementTransformation &Tr,
                            const Array<const Vector *> &elfun,
                            const Array2D<DenseMatrix *> &elmats) override
   {
      Vector shape[2];
      for (int i = 0; i < 2; i++)
      {
         shape[i].SetSize(el[i]->GetDof());
         for (int j = 0; j < 2; j++)
         {
            if (!IsGradientBlockEnabled(i,j)) { continue; }
            computed(i,j)++;
            elmats(i,j)->SetSize(el[i]->GetDof(), el[j]->GetDof());
            *elmats(i,j) = 0.0;
         }
      }

      const int order = 2*(el[0]->GetOrder() + el[1]->GetOrder()) + 2;
      const IntegrationRule &ir = IntRules.Get(el[0]->GetGeomType(), order);
      for (int q = 0; q < ir.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         Tr.SetIntPoint(&ip);
         const real_t w = ip.weight * Tr.Weight();
         el[0]->CalcPhysShape(Tr, shape[0]);
         el[1]->CalcPhysShape(Tr, shape[1]);
         const real_t u = shape[0] * (*elfun[0]);
         const real_t pr = shape[1] * (*elfun[1]);
         const real_t c[2][2] = {{3*u*u, u}, {pr, 1.0}};
         for (int i = 0; i < 2; i++)
         {
            for (int j = 0; j < 2; j++)
            {
               if (!IsGradientBlockEnabled(i,j)) { continue; }
               AddMult_a_VWt(w*c[i][j], shape[i], shape[j], *elmats(i,j));
            }
         }
      }
   }

   void AssembleFaceGrad(const Array<const FiniteElement *> &el1,
                         const Array<const FiniteElement *> &el2,
                         FaceElementTransformations &Tr,
                         const Array<const Vector *> &elfun,
                         const Array2D<DenseMatrix *> &elmats) override
   {
      Vector shape[2];
      for (int i = 0; i < 2; i++)
      {
         for (int j = 0; j < 2; j++)
         {
            if (!IsGradientBlockEnabled(i,j)) { continue; }
            computed(i,j)++;
            elmats(i,j)->SetSize(FaceDofs(*el1[i], *el2[i], Tr),
                                 FaceDofs(*el1[j], *el2[j], Tr));
            *elmats(i,j) = 0.0;
         }
      }

      const int order = 2*(el1[0]->GetOrder() + el1[1]->GetOrder()) + 2;
      const IntegrationRule &ir = IntRules.Get(Tr.GetGeometryType(), order);
      for (int q = 0; q < ir.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         Tr.SetAllIntPoints(&ip);
         const real_t w = ip.weight * Tr.Weight();
         FaceShape(*el1[0], *el2[0], Tr, shape[0]);
         FaceShape(*el1[1], *el2[1], Tr, shape[1]);
         const real_t u = shape[0] * (*elfun[0]);
         const real_t pr = shape[1] * (*elfun[1]);
         const real_t c[2][2] = {{3*u*u, u}, {pr, 1.0}};
         for (int i = 0; i < 2; i++)
         {
            for (int j = 0; j < 2; j++)
            {
               if (!IsGradientBlockEnabled(i,j)) { continue; }
               AddMult_a_VWt(w*c[i][j], shape[i], shape[j], *elmats(i,j));
            }
         }
      }
   }
};

/// Mask-unaware integrator contributing a mass matrix to block (1,1) only.
class Block11Only : public BlockNonlinearFormIntegrator
{
public:
   int calls = 0;

   void GetGradientBlockPattern(Array2D<int> &pattern) const override
   {
      pattern = 0;
      pattern(1,1) = 1;
   }

   void AssembleElementGrad(const Array<const FiniteElement *> &el,
                            ElementTransformation &Tr,
                            const Array<const Vector *> &elfun,
                            const Array2D<DenseMatrix *> &elmats) override
   {
      calls++;
      for (int i = 0; i < 2; i++)
      {
         for (int j = 0; j < 2; j++)
         {
            elmats(i,j)->SetSize(el[i]->GetDof(), el[j]->GetDof());
            *elmats(i,j) = 0.0;
         }
      }
      Vector shape(el[1]->GetDof());
      const IntegrationRule &ir = IntRules.Get(el[1]->GetGeomType(),
                                               2*el[1]->GetOrder());
      for (int q = 0; q < ir.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         Tr.SetIntPoint(&ip);
         el[1]->CalcPhysShape(Tr, shape);
         AddMult_a_VVt(ip.weight * Tr.Weight(), shape, *elmats(1,1));
      }
   }

   void AssembleFaceGrad(const Array<const FiniteElement *> &el1,
                         const Array<const FiniteElement *> &el2,
                         FaceElementTransformations &Tr,
                         const Array<const Vector *> &elfun,
                         const Array2D<DenseMatrix *> &elmats) override
   {
      calls++;
      for (int i = 0; i < 2; i++)
      {
         for (int j = 0; j < 2; j++)
         {
            elmats(i,j)->SetSize(FaceDofs(*el1[i], *el2[i], Tr),
                                 FaceDofs(*el1[j], *el2[j], Tr));
            *elmats(i,j) = 0.0;
         }
      }
      Vector shape;
      const IntegrationRule &ir = IntRules.Get(Tr.GetGeometryType(),
                                               2*el1[1]->GetOrder());
      for (int q = 0; q < ir.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         Tr.SetAllIntPoints(&ip);
         FaceShape(*el1[1], *el2[1], Tr, shape);
         AddMult_a_VVt(ip.weight * Tr.Weight(), shape, *elmats(1,1));
      }
   }
};

const Operator &Block(const Operator &op, int i, int j)
{
   return dynamic_cast<const BlockOperator &>(op).GetBlock(i, j);
}

bool IsUnset(const Operator &op, int i, int j)
{
   return dynamic_cast<const BlockOperator &>(op).IsZeroBlock(i, j);
}

/// Action of the (i,j) block @a blk on a fixed pseudo-random vector.
Vector BlockAction(const Operator &blk, int i, int j)
{
   Vector in(blk.Width()), out(blk.Height());
   in.Randomize(100 + 2*i + j);
   blk.Mult(in, out);
   return out;
}

real_t Diff(const Vector &a, const Vector &b)
{
   Vector d(a);
   d -= b;
   return d.Normlinf();
}

/// Where the integrators of TestMaskedGradient() are added. Mixed adds domain,
/// interior face and boundary face integrators together.
enum class Terms { Domain, InteriorFace, BdrFace, Mixed };

/// Checks shared by the serial and parallel forms. FormT is constructed on
/// @a fes; essential dofs of the first space are constrained.
template <typename FormT, typename FesT>
void TestMaskedGradient(Array<FesT *> &fes, Terms terms = Terms::Domain)
{
   Array<int> ess_bdr(fes[0]->GetMesh()->bdr_attributes.Max());
   ess_bdr = 1;
   if (terms != Terms::Domain)
   {
      // Keep unconstrained dofs on the boundary, for the boundary face terms.
      ess_bdr = 0;
      ess_bdr[0] = 1;
   }
   Array<int> no_bdr(ess_bdr.Size());
   no_bdr = 0;
   Array<Array<int> *> ess(2);
   ess[0] = &ess_bdr;
   ess[1] = &no_bdr;
   Array<Vector *> rhs(2);
   rhs = nullptr;

   // The boundary face integrators are restricted to some of the attributes.
   Array<int> some_bdr(ess_bdr.Size());
   some_bdr = 1;
   some_bdr[0] = 0;

   // 'main' and 'b11' are the integrators whose work is counted.
   auto make_form = [&](MaskedExample *&main, Block11Only *&b11)
   {
      auto *nf = new FormT(fes);
      switch (terms)
      {
         case Terms::Domain:
            nf->AddDomainIntegrator(main = new MaskedExample);
            nf->AddDomainIntegrator(b11 = new Block11Only);
            break;
         case Terms::InteriorFace:
            nf->AddInteriorFaceIntegrator(main = new MaskedExample);
            nf->AddInteriorFaceIntegrator(b11 = new Block11Only);
            break;
         case Terms::BdrFace:
            nf->AddBdrFaceIntegrator(main = new MaskedExample, some_bdr);
            nf->AddBdrFaceIntegrator(b11 = new Block11Only);
            break;
         case Terms::Mixed:
            nf->AddDomainIntegrator(new MaskedExample);
            nf->AddDomainIntegrator(new Block11Only);
            nf->AddInteriorFaceIntegrator(main = new MaskedExample);
            nf->AddInteriorFaceIntegrator(b11 = new Block11Only);
            nf->AddBdrFaceIntegrator(new MaskedExample, some_bdr);
            nf->AddBdrFaceIntegrator(new Block11Only);
            break;
      }
      nf->SetEssentialBC(ess, rhs);
      return std::unique_ptr<FormT>(nf);
   };

   MaskedExample *main = nullptr;
   Block11Only *b11 = nullptr;
   auto ref = make_form(main, b11);

   Vector x1(ref->Width()), x2(ref->Width());
   x1.Randomize(1);
   x2.Randomize(2);

   // Reference: full gradients at x1 and x2.
   Vector J1[2][2], J2[2][2];
   for (int pass = 0; pass < 2; pass++)
   {
      const Operator &J = ref->GetGradient(pass == 0 ? x1 : x2);
      for (int i = 0; i < 2; i++)
      {
         for (int j = 0; j < 2; j++)
         {
            (pass == 0 ? J1 : J2)[i][j] = BlockAction(Block(J, i, j), i, j);
         }
      }
   }
   REQUIRE(Diff(J1[0][0], J2[0][0]) > 1e-6);
   REQUIRE(Diff(J1[0][1], J2[0][1]) > 1e-6);
   // In parallel, a processor may have none of the faces of the integrators.
   const bool has_work = (b11->calls > 0);

   Array2D<int> mask(2, 2);

   SECTION("Only requested blocks are assembled and returned")
   {
      auto nf = make_form(main, b11);
      const Operator &full = nf->GetGradient(x1);
      // Blocks of the full gradient at x1, held across the next calls.
      const Operator *held[2][2];
      for (int i = 0; i < 2; i++)
      {
         for (int j = 0; j < 2; j++) { held[i][j] = &Block(full, i, j); }
      }
      const int b11_calls = b11->calls;
      Array2D<int> computed(main->computed);

      mask = 0;
      mask(0,0) = 1;
      const Operator *part = &nf->GetGradient(x2, mask);

      // Only block (0,0) is recomputed, and Block11Only is skipped.
      REQUIRE(b11->calls == b11_calls);
      REQUIRE((main->computed(0,0) > computed(0,0)) == has_work);
      REQUIRE(main->computed(0,1) == computed(0,1));
      REQUIRE(main->computed(1,0) == computed(1,0));
      REQUIRE(main->computed(1,1) == computed(1,1));

      // The returned operator holds the requested block only.
      REQUIRE(!IsUnset(*part, 0, 0));
      REQUIRE(IsUnset(*part, 0, 1));
      REQUIRE(IsUnset(*part, 1, 0));
      REQUIRE(IsUnset(*part, 1, 1));
      REQUIRE(Diff(BlockAction(Block(*part, 0, 0), 0, 0), J2[0][0]) < 1e-12);

      // Blocks that were not requested again are still valid, at x1.
      REQUIRE(Diff(BlockAction(*held[0][1], 0, 1), J1[0][1]) < 1e-12);
      REQUIRE(Diff(BlockAction(*held[1][0], 1, 0), J1[1][0]) < 1e-12);
      REQUIRE(Diff(BlockAction(*held[1][1], 1, 1), J1[1][1]) < 1e-12);

      // Off-diagonal blocks only; (1,1) from the first call is still valid.
      mask = 0;
      mask(0,1) = mask(1,0) = 1;
      const Operator *block00 = &Block(*part, 0, 0);
      part = &nf->GetGradient(x2, mask);
      REQUIRE(b11->calls == b11_calls);
      REQUIRE(IsUnset(*part, 0, 0));
      REQUIRE(IsUnset(*part, 1, 1));
      REQUIRE(Diff(BlockAction(Block(*part, 0, 1), 0, 1), J2[0][1]) < 1e-12);
      REQUIRE(Diff(BlockAction(Block(*part, 1, 0), 1, 0), J2[1][0]) < 1e-12);
      REQUIRE(Diff(BlockAction(*block00, 0, 0), J2[0][0]) < 1e-12);
      REQUIRE(Diff(BlockAction(*held[1][1], 1, 1), J1[1][1]) < 1e-12);

      // The mask is not left on the integrators: a full request, and a direct
      // call of an integrator, assemble everything again.
      const Operator &again = nf->GetGradient(x1);
      REQUIRE((b11->calls > b11_calls) == has_work);
      for (int i = 0; i < 2; i++)
      {
         for (int j = 0; j < 2; j++)
         {
            REQUIRE(Diff(BlockAction(Block(again, i, j), i, j),
                         J1[i][j]) < 1e-12);
         }
      }
   }

   SECTION("A first request may be partial")
   {
      auto nf = make_form(main, b11);
      mask = 0;
      mask(1,1) = 1;
      const Operator &part = nf->GetGradient(x2, mask);
      REQUIRE(IsUnset(part, 0, 0));
      REQUIRE(IsUnset(part, 0, 1));
      REQUIRE(IsUnset(part, 1, 0));
      REQUIRE(!IsUnset(part, 1, 1));
      REQUIRE((b11->calls > 0) == has_work);
      REQUIRE(main->computed(0,0) == 0);
      REQUIRE((main->computed(1,1) > 0) == has_work);
      REQUIRE(Diff(BlockAction(Block(part, 1, 1), 1, 1), J2[1][1]) < 1e-12);

      // The other blocks can still be assembled afterwards.
      const Operator &full = nf->GetGradient(x1);
      for (int i = 0; i < 2; i++)
      {
         for (int j = 0; j < 2; j++)
         {
            REQUIRE(Diff(BlockAction(Block(full, i, j), i, j),
                         J1[i][j]) < 1e-12);
         }
      }
   }

   SECTION("Every mask")
   {
      auto nf = make_form(main, b11);
      for (int m = 0; m < 16; m++)
      {
         CAPTURE(m);
         // All blocks at x1, then the blocks of mask number m at x2.
         const Operator &full = nf->GetGradient(x1);
         const Operator *held[2][2];
         for (int i = 0; i < 2; i++)
         {
            for (int j = 0; j < 2; j++)
            {
               held[i][j] = &Block(full, i, j);
               mask(i,j) = (m >> (2*i + j)) & 1;
            }
         }
         const Operator &part = nf->GetGradient(x2, mask);
         for (int i = 0; i < 2; i++)
         {
            for (int j = 0; j < 2; j++)
            {
               CAPTURE(i, j);
               REQUIRE(IsUnset(part, i, j) == !mask(i,j));
               if (mask(i,j))
               {
                  REQUIRE(Diff(BlockAction(Block(part, i, j), i, j),
                               J2[i][j]) < 1e-12);
               }
               else
               {
                  // Not requested: the block returned before is unchanged.
                  REQUIRE(Diff(BlockAction(*held[i][j], i, j),
                               J1[i][j]) < 1e-12);
               }
            }
         }
      }
   }
}

/// Refine every third element of @a mesh, creating hanging nodes.
void RefineNonconforming(Mesh &mesh)
{
   Array<int> elements;
   for (int i = 0; i < mesh.GetNE(); i += 3) { elements.Append(i); }
   mesh.GeneralRefinement(elements, 1);
}

/// Collections for the face integrator tests: the second field is always
/// discontinuous, the first one is continuous if @a h1 is set.
std::unique_ptr<FiniteElementCollection> FaceTestCollection(int field, bool h1)
{
   if (field == 0 && h1) { return std::make_unique<H1_FECollection>(2, 2); }
   return std::make_unique<L2_FECollection>(field == 0 ? 2 : 1, 2);
}

TEST_CASE("BlockNonlinearForm masked gradient",
          "[BlockNonlinearForm], [GetGradient]")
{
   const bool nonconforming = GENERATE(false, true);
   CAPTURE(nonconforming);

   Mesh mesh = Mesh::MakeCartesian2D(4, 4, Element::QUADRILATERAL);
   if (nonconforming)
   {
      mesh.EnsureNCMesh();
      mesh.RandomRefinement(0.5);
   }
   H1_FECollection ufec(2, 2), pfec(1, 2);
   FiniteElementSpace ufes(&mesh, &ufec), pfes(&mesh, &pfec);
   Array<FiniteElementSpace *> fes(2);
   fes[0] = &ufes;
   fes[1] = &pfes;

   TestMaskedGradient<BlockNonlinearForm, FiniteElementSpace>(fes);
}

TEST_CASE("BlockNonlinearForm masked face gradient",
          "[BlockNonlinearForm], [GetGradient]")
{
   const bool nonconforming = GENERATE(false, true);
   const bool h1 = GENERATE(false, true);
   const Terms terms = GENERATE(Terms::InteriorFace, Terms::BdrFace,
                                Terms::Mixed);
   CAPTURE(nonconforming, h1, static_cast<int>(terms));

   Mesh mesh = Mesh::MakeCartesian2D(4, 4, Element::QUADRILATERAL);
   if (nonconforming) { RefineNonconforming(mesh); }
   auto ufec = FaceTestCollection(0, h1), pfec = FaceTestCollection(1, h1);
   FiniteElementSpace ufes(&mesh, ufec.get()), pfes(&mesh, pfec.get());
   Array<FiniteElementSpace *> fes(2);
   fes[0] = &ufes;
   fes[1] = &pfes;

   TestMaskedGradient<BlockNonlinearForm, FiniteElementSpace>(fes, terms);
}

#ifdef MFEM_USE_MPI
TEST_CASE("ParBlockNonlinearForm masked face gradient",
          "[Parallel], [ParBlockNonlinearForm], [GetGradient]")
{
   const bool nonconforming = GENERATE(false, true);
   const bool h1 = GENERATE(false, true);
   const Terms terms = GENERATE(Terms::InteriorFace, Terms::BdrFace,
                                Terms::Mixed);
   CAPTURE(nonconforming, h1, static_cast<int>(terms));

   // The interior face terms include the faces shared between processors.
   Mesh mesh = Mesh::MakeCartesian2D(8, 8, Element::QUADRILATERAL);
   if (nonconforming) { RefineNonconforming(mesh); }
   ParMesh pmesh(MPI_COMM_WORLD, mesh);
   mesh.Clear();
   auto ufec = FaceTestCollection(0, h1), pfec = FaceTestCollection(1, h1);
   ParFiniteElementSpace ufes(&pmesh, ufec.get()), pfes(&pmesh, pfec.get());
   Array<ParFiniteElementSpace *> fes(2);
   fes[0] = &ufes;
   fes[1] = &pfes;

   TestMaskedGradient<ParBlockNonlinearForm, ParFiniteElementSpace>(fes, terms);
}

TEST_CASE("ParBlockNonlinearForm masked gradient",
          "[Parallel], [ParBlockNonlinearForm], [GetGradient]")
{
   Mesh mesh = Mesh::MakeCartesian2D(8, 8, Element::QUADRILATERAL);
   ParMesh pmesh(MPI_COMM_WORLD, mesh);
   mesh.Clear();
   H1_FECollection ufec(2, 2), pfec(1, 2);
   ParFiniteElementSpace ufes(&pmesh, &ufec), pfes(&pmesh, &pfec);
   Array<ParFiniteElementSpace *> fes(2);
   fes[0] = &ufes;
   fes[1] = &pfes;

   TestMaskedGradient<ParBlockNonlinearForm, ParFiniteElementSpace>(fes);

   // Repeated full requests return the same operator object.
   ParBlockNonlinearForm nf(fes);
   nf.AddDomainIntegrator(new MaskedExample);
   Vector x(nf.Width());
   x.Randomize(3);
   const Operator *full = &nf.GetGradient(x);
   REQUIRE(full == &nf.GetGradient(x));
}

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
#endif

} // namespace blocknonlinearform

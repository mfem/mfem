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

using namespace mfem;

namespace project_element_l2
{

TEST_CASE("ELEMENT_L2 ProjectCoefficient H1 Tetrahedra",
          "[GridFunction]")
{
   const int order = GENERATE(1, 2, 3, 4);
   CAPTURE(order);

   // Two tetrahedra sharing a face. The integrals of the cubic H1 edge basis
   // functions vanish on each element.
   Mesh mesh(3, 5, 2);
   mesh.AddVertex(0.0, 0.0, 0.0);
   mesh.AddVertex(1.0, 0.0, 0.0);
   mesh.AddVertex(0.0, 1.0, 0.0);
   mesh.AddVertex(0.0, 0.0, 1.0);
   mesh.AddVertex(0.0, 0.0, -0.5);
   mesh.AddTet(0, 1, 2, 3);
   mesh.AddTet(2, 1, 0, 4);
   mesh.FinalizeTetMesh(1, 0, true);

   H1_FECollection fec(order, mesh.Dimension());
   FiniteElementSpace fes(&mesh, &fec);

   // The element-local L2 projections reproduce functions in the space
   FunctionCoefficient coeff([](const Vector &x)
   {
      return 1.0 + 2.0*x(0) + 3.0*x(1) + 4.0*x(2);
   });

   GridFunction gf(&fes);
   gf.ProjectCoefficient(coeff, ProjectType::ELEMENT_L2);

   for (int i = 0; i < gf.Size(); i++)
   {
      REQUIRE(std::isfinite(gf(i)));
   }
   REQUIRE(gf.ComputeL2Error(coeff) == MFEM_Approx(0.0));
}

/** @brief Return a rule with positive weights that is much finer than the rules
    of the projection and does not depend on #IntRules. */
static IntegrationRule ReferenceRule(Geometry::Type geom)
{
   const int order = 71;
   StroudIntegrationRules rules;
   if (geom != Geometry::PRISM) { return rules.Get(geom, order); }

   const IntegrationRule &ir_t = rules.Get(Geometry::TRIANGLE, order);
   IntegrationRule ir_s;
   QuadratureFunctions1D::GaussLegendre(order/2 + 1, &ir_s);
   const int nt = ir_t.GetNPoints();
   IntegrationRule ir(nt * ir_s.GetNPoints());
   for (int i = 0; i < ir.GetNPoints(); i++)
   {
      const IntegrationPoint &ip_t = ir_t.IntPoint(i % nt);
      const IntegrationPoint &ip_s = ir_s.IntPoint(i / nt);
      ir.IntPoint(i).Set(ip_t.x, ip_t.y, ip_s.x, ip_t.weight * ip_s.weight);
   }
   return ir;
}

/// Compute the integrals of |shape| over element @a e of @a fes with rule @a ir.
static void ComputeWeights(FiniteElementSpace &fes, int e,
                           const IntegrationRule &ir, Vector &weights)
{
   const FiniteElement &el = *fes.GetFE(e);
   IsoparametricTransformation tr;
   fes.GetElementTransformation(e, &tr);
   Vector shape(el.GetDof());
   DenseMatrix vshape(el.GetDof(),
                      std::max(tr.GetSpaceDim(), el.GetRangeDim()));
   weights.SetSize(el.GetDof());
   weights = 0.0;
   for (int q = 0; q < ir.GetNPoints(); q++)
   {
      const IntegrationPoint &ip = ir.IntPoint(q);
      tr.SetIntPoint(&ip);
      if (el.GetRangeType() == FiniteElement::VECTOR)
      {
         el.CalcPhysVShape(tr, vshape);
         vshape.GetRowl2(shape);
      }
      else
      {
         el.CalcPhysShape(tr, shape);
      }
      shape.Abs();
      weights.Add(ip.weight*tr.Weight(), shape);
   }
}

/// Gives access to the averaging weights of the ELEMENT_L2 projection.
class WeightsGridFunction : public GridFunction
{
public:
   using GridFunction::GridFunction;
   using GridFunction::ProjectCoefficientElementL2_;
};

/** @brief Check all dofs of an ELEMENT_L2 projection on two elements.

    @param[in] fes         Space on two elements with attributes 1 and 2.
    @param[in] num_shared  Number of dofs that the elements share.
    @param[in] one         A constant.
    @param[in] one_four    @a one times 1 on attribute 1 and 4 on attribute 2.
    @param[in] tol         Tolerance for the average, a value from 1 to 4.

    The element projections reproduce constants, so a dof has to be its value
    for @a one times the average of 1 and 4 over the elements that contain it,
    with the integrals of |shape| as weights. */
template <typename CoefficientType>
static void CheckDofs(FiniteElementSpace &fes, int num_shared,
                      CoefficientType &one, CoefficientType &one_four,
                      real_t tol)
{
   GridFunction gf_one(&fes);
   gf_one.ProjectCoefficient(one);
   WeightsGridFunction gf(&fes);
   Vector sum_weights;
   gf.ProjectCoefficientElementL2_(one_four, gf, sum_weights);

   Vector sum(fes.GetNDofs()), weighted(fes.GetNDofs());
   Array<int> num_elem(fes.GetNDofs()), dofs;
   sum = 0.0;
   weighted = 0.0;
   num_elem = 0;
   for (int e = 0; e < fes.GetNE(); e++)
   {
      const IntegrationRule ir = ReferenceRule(fes.GetFE(e)->GetGeomType());
      REQUIRE(ir.GetWeights().Min() > 0.0);
      Vector weights;
      ComputeWeights(fes, e, ir, weights);
      fes.GetElementDofs(e, dofs);
      for (int j = 0; j < dofs.Size(); j++)
      {
         const int i = FiniteElementSpace::DecodeDof(dofs[j]);
         sum(i) += weights(j);
         weighted(i) += weights(j) * (fes.GetAttribute(e) == 1 ? 1.0 : 4.0);
         num_elem[i]++;
      }
   }

   int shared = 0;
   for (int i = 0; i < gf.Size(); i++)
   {
      CAPTURE(i, num_elem[i]);
      REQUIRE(sum(i) > 0.0);
      REQUIRE(sum_weights(i) > 0.0);
      const real_t value = gf(i) / sum_weights(i);
      const real_t average = weighted(i) / sum(i);
      if (num_elem[i] == 1)
      {
         REQUIRE(value == MFEM_Approx(average * gf_one(i), 1e-4, 1e-4));
         continue;
      }
      shared++;
      const real_t ratio = value / gf_one(i);
      REQUIRE(ratio > 1.0 - 1e-4);
      REQUIRE(ratio < 4.0 + 1e-4);
      REQUIRE(ratio == MFEM_Approx(average, tol, 0.0));
   }
   REQUIRE(shared == num_shared);
}

/// Return the @a num_shared dofs that the two elements of an H1 space share.
static Array<int> SharedDofs(const FiniteElementSpace &fes, int num_shared)
{
   Array<int> dofs, dofs_1, shared;
   fes.GetElementDofs(0, dofs);
   fes.GetElementDofs(1, dofs_1);
   for (int i : dofs)
   {
      if (dofs_1.Find(i) >= 0) { shared.Append(i); }
   }
   REQUIRE(shared.Size() == num_shared);
   return shared;
}

/// An element of low order that claims to have a higher order.
class ClaimedOrderElement : public NodalFiniteElement
{
   const FiniteElement &fe;

public:
   ClaimedOrderElement(const FiniteElement &fe_, int order)
      : NodalFiniteElement(fe_.GetDim(), fe_.GetGeomType(), fe_.GetDof(),
                           order), fe(fe_)
   { Nodes = fe.GetNodes(); }
   void CalcShape(const IntegrationPoint &ip, Vector &shape) const override
   { fe.CalcShape(ip, shape); }
   void CalcDShape(const IntegrationPoint &ip,
                   DenseMatrix &dshape) const override
   { fe.CalcDShape(ip, dshape); }
};

/** @brief Cubic H1 space with such elements. It uses the rules of order 2p+1 at
    a small part of the cost of the elements with that p. */
class ClaimedOrderCollection : public FiniteElementCollection
{
   H1_FECollection h1;
   ClaimedOrderElement tri, tet, prism;

public:
   ClaimedOrderCollection(int p)
      : FiniteElementCollection(p), h1(3),
        tri(*h1.FiniteElementForGeometry(Geometry::TRIANGLE), p),
        tet(*h1.FiniteElementForGeometry(Geometry::TETRAHEDRON), p),
        prism(*h1.FiniteElementForGeometry(Geometry::PRISM), p)
   { }
   const FiniteElement *
   FiniteElementForGeometry(Geometry::Type geom) const override
   {
      if (geom == Geometry::TRIANGLE) { return &tri; }
      if (geom == Geometry::TETRAHEDRON) { return &tet; }
      if (geom == Geometry::PRISM) { return &prism; }
      return h1.FiniteElementForGeometry(geom);
   }
   int DofForGeometry(Geometry::Type geom) const override
   { return h1.DofForGeometry(geom); }
   const int *DofOrderForOrientation(Geometry::Type geom,
                                     int ori) const override
   { return h1.DofOrderForOrientation(geom, ori); }
   int GetContType() const override { return h1.GetContType(); }
};

TEST_CASE("ELEMENT_L2 ProjectCoefficient High Order Simplices",
          "[GridFunction]")
{
   // The default rules of order 2p+1 have negative weights from p = 10 on
   // tetrahedra and from p = 13 on triangles and prisms.
   // The largest errors of the average are 0.009 for H1 and 0.003 for RT and
   // ND_R2D. The mean 2.5 is off by over 0.4.
   Vector values({1.0, 4.0});
   PWConstCoefficient one_four(values);

   SECTION("H1 on a prism and a tetrahedron")
   {
      const int p = GENERATE(10, 13);
      CAPTURE(p);
      ClaimedOrderCollection fec(p);
      Vector first;
      for (int k = 0; k < 3; k++)
      {
         Mesh mesh(3, 7, 2);
         mesh.AddVertex(0.0, 0.0, 0.0);
         mesh.AddVertex(1.0, 0.0, 0.0);
         mesh.AddVertex(0.0, 1.0, 0.0);
         mesh.AddVertex(0.0, 0.0, 1.0);
         mesh.AddVertex(1.0, 0.0, 1.0);
         mesh.AddVertex(0.0, 1.0, 1.0);
         mesh.AddVertex(0.0, 0.0, 2.0);
         mesh.AddWedge(0, 1, 2, 3, 4, 5, 1);
         mesh.AddTet(3 + k, 3 + (k + 1) % 3, 3 + (k + 2) % 3, 6, 2);
         mesh.FinalizeTopology();
         mesh.Finalize(false, true);

         FiniteElementSpace fes(&mesh, &fec);
         GridFunction gf(&fes);
         gf.ProjectCoefficient(one_four, ProjectType::ELEMENT_L2);
         if (k == 0)
         {
            ConstantCoefficient one(1.0);
            CheckDofs<Coefficient>(fes, 10, one, one_four, 0.02);
            first = gf;
         }
         // The order of the vertices in the tetrahedron does not matter
         for (int i : SharedDofs(fes, 10))
         {
            CAPTURE(k, i);
            REQUIRE(gf(i) == MFEM_Approx(first(i), 1e-8, 0.0));
         }
      }
   }

   SECTION("H1 on two elements of the same type")
   {
      // The average is weighted with the volumes, 5:1 and 2:1. The default rules
      // give this too, since they are symmetric in the vertices.
      const int dim = GENERATE(2, 3);
      CAPTURE(dim);
      Mesh mesh(dim, dim + 2, 2);
      mesh.AddVertex(0.0, 0.0, 0.0);
      mesh.AddVertex(1.0, 0.0, 0.0);
      mesh.AddVertex(0.0, 1.0, 0.0);
      if (dim == 2)
      {
         mesh.AddVertex(0.6, 0.6);
         mesh.AddTriangle(0, 1, 2, 1);
         mesh.AddTriangle(1, 3, 2, 2);
      }
      else
      {
         mesh.AddVertex(0.0, 0.0, 1.0);
         mesh.AddVertex(0.0, 0.0, -0.5);
         mesh.AddTet(0, 1, 2, 3, 1);
         mesh.AddTet(0, 2, 1, 4, 2);
      }
      mesh.FinalizeTopology();
      mesh.Finalize(false, true);

      ClaimedOrderCollection fec(dim == 2 ? 13 : 10);
      FiniteElementSpace fes(&mesh, &fec);
      GridFunction gf(&fes);
      gf.ProjectCoefficient(one_four, ProjectType::ELEMENT_L2);
      for (int i : SharedDofs(fes, dim == 2 ? 4 : 10))
      {
         CAPTURE(i);
         REQUIRE(gf(i) == MFEM_Approx(dim == 2 ? 1.5 : 2.0, 1e-8, 0.0));
      }
   }

   SECTION("Two triangles")
   {
      Mesh mesh(2, 4, 2);
      mesh.AddVertex(0.0, 0.0);
      mesh.AddVertex(1.0, 0.0);
      mesh.AddVertex(0.0, 1.0);
      mesh.AddVertex(0.6, 0.6);
      mesh.AddTriangle(0, 1, 2, 1);
      mesh.AddTriangle(1, 3, 2, 2);
      mesh.FinalizeTriMesh(1, 0, true);

      SECTION("RT")
      {
         RT_FECollection fec(12, mesh.Dimension());
         FiniteElementSpace fes(&mesh, &fec);
         Vector ones({1.0, 1.0});
         VectorConstantCoefficient one(ones);
         ScalarVectorProductCoefficient one_four_vec(one_four, one);
         CheckDofs<VectorCoefficient>(fes, 13, one, one_four_vec, 0.01);
      }
      SECTION("ND_R2D") // three components on a 2D mesh
      {
         ND_R2D_FECollection fec(13, mesh.Dimension());
         FiniteElementSpace fes(&mesh, &fec);
         Vector values_nd({1.0, 0.0, 1.0});
         VectorConstantCoefficient one(values_nd);
         ScalarVectorProductCoefficient one_four_vec(one_four, one);
         CheckDofs<VectorCoefficient>(fes, 27, one, one_four_vec, 0.01);
      }
   }
}

TEST_CASE("ELEMENT_L2 ProjectCoefficient User Rule", "[GridFunction]")
{
   // A rule set by the user gives the averaging weights, even if it has negative
   // weights. It can be set only once, so its order must not be used elsewhere.
   const int p = 50, order = 2*p + 1;
   if (!IntRules.IsUserSet(Geometry::TRIANGLE, order))
   {
      IntegrationRules rules;
      auto *ir = new IntegrationRule(rules.Get(Geometry::TRIANGLE, 27));
      ir->SetOrder(order);
      IntRules.Set(Geometry::TRIANGLE, order, *ir); // takes ownership
   }

   const bool prism = GENERATE(false, true); // uses the rule of the triangle
   CAPTURE(prism);
   Mesh mesh = prism ? Mesh::MakeCartesian3D(1, 1, 1, Element::WEDGE)
               : Mesh::MakeCartesian2D(1, 1, Element::TRIANGLE);
   ClaimedOrderCollection fec(p);
   FiniteElementSpace fes(&mesh, &fec);
   const IntegrationRule &ir = IntRules.Get(mesh.GetElementGeometry(0), order);
   REQUIRE(ir.GetWeights().Min() < 0.0);

   ConstantCoefficient one(1.0);
   WeightsGridFunction gf(&fes);
   Vector sum_weights, weights, expected(fes.GetNDofs());
   gf.ProjectCoefficientElementL2_(one, gf, sum_weights);
   expected = 0.0;
   for (int e = 0; e < fes.GetNE(); e++)
   {
      Array<int> dofs;
      fes.GetElementDofs(e, dofs);
      ComputeWeights(fes, e, ir, weights);
      expected.AddElementVector(dofs, weights);
   }
   for (int i = 0; i < expected.Size(); i++)
   {
      CAPTURE(i);
      REQUIRE(sum_weights(i) == MFEM_Approx(expected(i)));
   }
}

TEST_CASE("ELEMENT_L2 ProjectCoefficient Quadrature Functions",
          "[GridFunction]")
{
   // Coefficients with samples at the points of the default rule of order 2p+1,
   // for the lowest p where that rule has negative weights.
   const int dim = GENERATE(2, 3);
   const int p = dim == 2 ? 13 : 10;
   CAPTURE(dim);

   Mesh mesh(dim, dim + 1, 1);
   mesh.AddVertex(0.0, 0.0, 0.0);
   mesh.AddVertex(1.0, 0.0, 0.0);
   mesh.AddVertex(0.0, 1.0, 0.0);
   if (dim == 2) { mesh.AddTriangle(0, 1, 2); }
   else
   {
      mesh.AddVertex(0.0, 0.0, 1.0);
      mesh.AddTet(0, 1, 2, 3);
   }
   mesh.FinalizeMesh();
   QuadratureSpace qs(mesh, IntRules.Get(mesh.GetElementGeometry(0), 2*p + 1));

   SECTION("Scalar")
   {
      ClaimedOrderCollection fec(p);
      FiniteElementSpace fes(&mesh, &fec);
      FunctionCoefficient coeff([](const Vector &x)
      {
         return 1.0 + x(0)*x(1) + x(0)*x(0);
      });
      QuadratureFunction qf(qs);
      coeff.Project(qf);
      QuadratureFunctionCoefficient qf_coeff(qf);
      SumCoefficient sum(1.0, qf_coeff);

      GridFunction gf(&fes), gf_sum(&fes), expected(&fes);
      gf.ProjectCoefficient(qf_coeff, ProjectType::ELEMENT_L2);
      gf_sum.ProjectCoefficient(sum, ProjectType::ELEMENT_L2);
      expected.ProjectCoefficient(coeff);
      for (int i = 0; i < gf.Size(); i++)
      {
         CAPTURE(i);
         REQUIRE(gf(i) == MFEM_Approx(expected(i), 1e-5));
         REQUIRE(gf_sum(i) == MFEM_Approx(1.0 + expected(i), 1e-5));
      }
   }

   if (dim == 2) // slow in 3D
   {
      SECTION("Vector")
      {
         RT_FECollection fec(p - 1, dim);
         FiniteElementSpace fes(&mesh, &fec);
         VectorFunctionCoefficient coeff(dim, [](const Vector &x, Vector &v)
         {
            v(0) = 1.0 + x(0)*x(1);
            v(1) = 2.0 - x(0)*x(0);
         });
         QuadratureFunction qf(qs, dim);
         coeff.Project(qf);
         VectorQuadratureFunctionCoefficient qf_coeff(qf);

         GridFunction gf(&fes), expected(&fes);
         gf.ProjectCoefficient(qf_coeff, ProjectType::ELEMENT_L2);
         expected.ProjectCoefficient(coeff);
         for (int i = 0; i < gf.Size(); i++)
         {
            CAPTURE(i);
            REQUIRE(gf(i) == MFEM_Approx(expected(i), 1e-4));
         }
      }
   }
}

} // namespace project_element_l2

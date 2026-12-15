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

// Implementation of Surface and Cutcell IntegrationRule(s) classes

#include "fem.hpp"
#include "cut_quadrature.hpp"
#include "cut_quadrature_moment.hpp"
#include <cmath>
#include <limits>

using namespace std;

namespace mfem
{

#ifdef MFEM_USE_LAPACK

// Level-set sign/root tolerance, SVD cutoff, and edge-orientation threshold.
#ifdef MFEM_USE_DOUBLE
constexpr real_t tol_sign = 1e-12;
constexpr real_t tol_svd = 1e-12;
constexpr real_t tol_cross = 1e-15;
#else
constexpr real_t tol_sign = 1e-5;
constexpr real_t tol_svd = 1e-5;
constexpr real_t tol_cross = 1e-7;
#endif

real_t MomentFittingIntRules::Eval(
   ElementTransformation &transformation,
   const IntegrationPoint &point) const
{
   Vector coordinates(transformation.GetSpaceDim());
   transformation.Transform(point, coordinates);
   IntegrationPoint reference;
   reference.Set(coordinates.GetData(), coordinates.Size());
   return level_set_sign * level_set.Eval(reference);
}

bool MomentFittingIntRules::EvalGradient(
   ElementTransformation &transformation,
   const IntegrationPoint &point, Vector &gradient) const
{
   Vector coordinates(transformation.GetSpaceDim());
   transformation.Transform(point, coordinates);
   IntegrationPoint reference;
   reference.Set(coordinates.GetData(), coordinates.Size());
   Vector reference_gradient;
   level_set.EvalGradient(reference, reference_gradient);
   if (reference_gradient.Size() != transformation.GetSpaceDim())
   {
      return false;
   }
   for (int component = 0; component < reference_gradient.Size(); ++component)
   {
      if (!std::isfinite(reference_gradient(component))) { return false; }
   }
   transformation.SetIntPoint(&point);
   transformation.Jacobian().MultTranspose(reference_gradient, gradient);
   gradient *= level_set_sign;
   if (gradient.Size() != transformation.GetDimension())
   {
      return false;
   }
   for (int component = 0; component < gradient.Size(); ++component)
   {
      if (!std::isfinite(gradient(component))) { return false; }
   }
   return true;
}

bool MomentFittingIntRules::EvalUnitNormal(
   ElementTransformation &transformation,
   const IntegrationPoint &point, Vector &normal) const
{
   if (!EvalGradient(transformation, point, normal)) { return false; }
   const real_t norm = normal.Norml2();
   if (!std::isfinite(norm) || norm <= 0.) { return false; }
   normal *= -1. / norm;
   for (int component = 0; component < normal.Size(); ++component)
   {
      if (!std::isfinite(normal(component))) { return false; }
   }
   return true;
}

void MomentFittingIntRules::InitSurface(int order, ElementTransformation& Tr)
{
   Init(order);
   dim = Tr.GetDimension();
   if (Tr.GetDimension() == 1)
   {
      nBasis = -1;
      IntegrationRules irs(0, Quadrature1D::GaussLegendre);
      ir = irs.Get(Geometry::SEGMENT, 0);
   }
   else
   {
      if (Tr.GetDimension() == 2)
      {
         nBasis = 2 * (Order + 1) + static_cast<int>(Order * (Order + 1) / 2);
      }
      else if (Tr.GetDimension() == 3)
      {
         if (Order== 0) { nBasis = 3; }
         else if (Order== 1) { nBasis = 11; }
         else if (Order== 2) { nBasis = 26; }
         else if (Order== 3) { nBasis = 50; }
         else if (Order== 4) { nBasis = 85; }
         else if (Order== 5) { nBasis = 133; }
         else if (Order== 6) { nBasis = 196; }
         else if (Order>= 7) { nBasis = 276; Order = 7; }
      }

      // compute the quadrature points
      int qorder = 0;
      IntegrationRules irs(0, Quadrature1D::GaussLegendre);
      ir = irs.Get(Tr.GetGeometryType(), qorder);
      for (; ir.GetNPoints() <= nBasis; qorder++)
      {
         ir = irs.Get(Tr.GetGeometryType(), qorder);
      }
   }
   if (fixed_points && Tr.GetDimension() > 1) { ir = *fixed_points; }
}

void MomentFittingIntRules::InitVolume(int order, ElementTransformation& Tr)
{
   order++;
   InitSurface(order, Tr);
   Order--;

   nBasisVolume = 0;
   if (Tr.GetDimension() == 1)
   {
      nBasisVolume = -1;
      IntegrationRules irs(0, Quadrature1D::GaussLegendre);
      ir = irs.Get(Geometry::SEGMENT, Order);
   }
   else
   {
      if (Tr.GetDimension() == 2)
      {
         nBasisVolume = (int)((Order + 1) * (Order + 2) / 2);
      }
      else if (Tr.GetDimension() == 3)
      {
         nBasisVolume = (int)((Order + 1) * (Order + 2) * (Order + 3) / 6);
      }

      // assemble the matrix
      DenseMatrix Mat(nBasisVolume, ir.GetNPoints());
      for (int ip = 0; ip < ir.GetNPoints(); ip++)
      {
         Vector shape;
         if (Tr.GetDimension() == 2)
         {
            Basis2D(ir.IntPoint(ip), shape);
         }
         else if (Tr.GetDimension() == 3)
         {
            Basis3D(ir.IntPoint(ip), shape);
         }

         Mat.SetCol(ip, shape);
      }

      // compute the SVD for the matrix
      VolumeSVD = new DenseMatrixSVD(Mat, 'A', 'A');
      VolumeSVD->Eval(Mat);
   }

}

void MomentFittingIntRules::ComputeFaceWeights(ElementTransformation& Tr)
{
   int elem = Tr.ElementNo;
   const Mesh *mesh = Tr.mesh;

   if (FaceIP.Size() == 0)
   {
      FaceWeightsComp.SetSize(mesh->GetNFaces());
      FaceWeightsComp = 0.;
   }

   const Element* me = mesh->GetElement(elem);
   IsoparametricTransformation Trafo;
   mesh->GetElementTransformation(elem, &Trafo);

   Array<int> faces;
   Array<int> cor;
   mesh->GetElementFaces(elem, faces, cor);

   for (int face = 0; face < me->GetNFaces(); face++)
   {
      if (FaceWeightsComp(faces[face]) == 0.)
      {
         FaceWeightsComp(faces[face]) = 1.;
         Array<int> verts;
         mesh->GetFaceVertices(faces[face], verts);
         Vector pointA(mesh->SpaceDimension());
         Vector pointB(mesh->SpaceDimension());
         Vector pointC(mesh->SpaceDimension());
         Vector pointD(mesh->SpaceDimension());
         for (int d = 0; d < mesh->SpaceDimension(); d++)
         {
            pointA(d) = (mesh->GetVertex(verts[0]))[d];
            pointB(d) = (mesh->GetVertex(verts[1]))[d];
            pointC(d) = (mesh->GetVertex(verts[2]))[d];
            pointD(d) = (mesh->GetVertex(verts[3]))[d];
         }

         // TODO - don't we lose the curvature with this local mesh setup?
         Mesh local_mesh(2,4,1,0,3);
         local_mesh.AddVertex(pointA);
         local_mesh.AddVertex(pointB);
         local_mesh.AddVertex(pointC);
         local_mesh.AddVertex(pointD);
         local_mesh.AddQuad(0,1,2,3);
         local_mesh.FinalizeQuadMesh(1);
         IsoparametricTransformation faceTrafo;
         local_mesh.GetElementTransformation(0, &faceTrafo);

         // The 3D face integrals are computed as 2D volumetric integrals.
         // The 2D face integrals are computed as 1D volumetric integrals.
         MomentFittingIntRules FaceRules(Order, level_set, level_set_sign);
         IntegrationRule FaceRule;
         FaceRules.GetVolumeIntegrationRule(faceTrafo, FaceRule);
         if (!FaceRule.GetNPoints())
         {
            ir.SetSize(0);
            return;
         }
         if (FaceIP.Size() != FaceRule.Size())
         {
            FaceIP.SetSize(FaceRule.Size());
            for (int ip = 0; ip < FaceRule.GetNPoints(); ip++)
            {
               FaceIP[ip].index = ip;
               IntegrationPoint &intp = FaceIP[ip];
               intp.x = FaceRule.IntPoint(ip).x;
               intp.y = FaceRule.IntPoint(ip).y;
               intp.weight = 0.;
            }

            FaceWeights.SetSize(FaceRule.GetNPoints(), mesh->GetNFaces());
            FaceWeights = 0.;

            FaceWeightsComp = 0.;
            FaceWeightsComp(faces[face]) = 1.;
         }

         for (int ip = 0; ip < FaceRule.GetNPoints(); ip++)
         {
            FaceWeights(ip, faces[face]) = FaceRule.IntPoint(ip).weight;
         }
      }
   }

   mesh->GetElementTransformation(elem, &Trafo);
}

bool MomentFittingIntRules::
FindBracketedRoot(ElementTransformation &transformation,
                  const Vector &positive, const Vector &negative,
                  Vector &root) const
{
   IntegrationPoint point;
   transformation.TransformBack(positive, point);
   const real_t positive_value = Eval(transformation, point);
   transformation.TransformBack(negative, point);
   const real_t negative_value = Eval(transformation, point);
   if (!std::isfinite(positive_value) ||
       !std::isfinite(negative_value))
   {
      return false;
   }

   const real_t scale = std::max(real_t(1),
                                 std::max(std::abs(positive_value),
                                          std::abs(negative_value)));
   const real_t tolerance = tol_sign * scale;
   if (std::abs(positive_value) <= tolerance)
   {
      root = positive;
      return true;
   }
   if (std::abs(negative_value) <= tolerance)
   {
      root = negative;
      return true;
   }
   // Exact signs preserve the bracket; tolerance is only for root acceptance.
   if (positive_value <= 0. || negative_value >= 0.)
   {
      return false;
   }

   Vector positive_point(positive);
   Vector negative_point(negative);
   const int maximum_iterations =
      std::numeric_limits<real_t>::digits + 1;
   for (int iteration = 0; iteration < maximum_iterations; ++iteration)
   {
      root = positive_point;
      root += negative_point;
      root *= 0.5;

      bool equals_positive = true;
      bool equals_negative = true;
      for (int component = 0; component < root.Size(); ++component)
      {
         equals_positive =
            equals_positive && root(component) == positive_point(component);
         equals_negative =
            equals_negative && root(component) == negative_point(component);
      }
      if (equals_positive || equals_negative)
      {
         return false;
      }

      transformation.TransformBack(root, point);
      const real_t value = Eval(transformation, point);
      if (!std::isfinite(value))
      {
         return false;
      }
      if (std::abs(value) <= tolerance)
      {
         return true;
      }
      if (value > 0.)
      {
         positive_point = root;
      }
      else
      {
         negative_point = root;
      }
   }

   return false;
}

void MomentFittingIntRules::ComputeSurfaceWeights1D(ElementTransformation& Tr)
{
   IntegrationPoint& intp = ir.IntPoint(0);
   IntegrationPoint ip0;
   ip0.x = 0.;
   IntegrationPoint ip1;
   ip1.x = 1.;
   const real_t value0 = Eval(Tr, ip0);
   const real_t value1 = Eval(Tr, ip1);
   Tr.SetIntPoint(&ip0);
   const bool root0 = std::abs(value0) <= tol_sign;
   const bool root1 = std::abs(value1) <= tol_sign;
   if (root0 && root1)
   {
      ir.SetSize(0);
      return;
   }
   // Surface membership at an endpoint is independent of orientation.
   if (root0 || root1)
   {
      intp.x = root0 ? 0. : 1.;
      intp.weight = 1. / Tr.Weight();
   }
   else if (value0 * value1 < 0.)
   {
      Vector point0(Tr.GetSpaceDim());
      Vector point1(Tr.GetSpaceDim());
      Tr.Transform(ip0, point0);
      Tr.Transform(ip1, point1);
      Vector root(Tr.GetSpaceDim());
      const bool converged =
         value0 > 0. ?
         FindBracketedRoot(Tr, point0, point1, root) :
         FindBracketedRoot(Tr, point1, point0, root);
      if (!converged)
      {
         ir.SetSize(0);
         return;
      }
      Tr.TransformBack(root, intp);
      intp.weight = 1. / Tr.Weight();
   }
   else
   {
      intp.x = .5;
      intp.weight = 0.;
   }
}

void MomentFittingIntRules::ComputeVolumeWeights1D(ElementTransformation& Tr)
{
   IntegrationRules irs(0, Quadrature1D::GaussLegendre);
   IntegrationRule ir2 = irs.Get(Geometry::SEGMENT, ir.GetOrder());

   IntegrationPoint ip0;
   ip0.x = 0.;
   IntegrationPoint ip1;
   ip1.x = 1.;
   const real_t value0 = Eval(Tr, ip0);
   const real_t value1 = Eval(Tr, ip1);
   Tr.SetIntPoint(&ip0);
   if (value0 * value1 < 0.)
   {
      Vector point0(Tr.GetSpaceDim());
      Vector point1(Tr.GetSpaceDim());
      Tr.Transform(ip0, point0);
      Tr.Transform(ip1, point1);
      Vector root(Tr.GetSpaceDim());
      const bool converged =
         value0 > 0. ?
         FindBracketedRoot(Tr, point0, point1, root) :
         FindBracketedRoot(Tr, point1, point0, root);
      if (!converged)
      {
         ir.SetSize(0);
         return;
      }
      IntegrationPoint root_point;
      Tr.TransformBack(root, root_point);
      const real_t length = value0 > 0. ?
                            root_point.x : 1. - root_point.x;
      if (value0 > 0.)
      {
         for (int ip = 0; ip < ir.GetNPoints(); ip++)
         {
            IntegrationPoint &intp = ir.IntPoint(ip);
            intp.x = ir2.IntPoint(ip).x * length;
            intp.weight = ir2.IntPoint(ip).weight * length;
         }
      }
      else
      {
         for (int ip = 0; ip < ir.GetNPoints(); ip++)
         {
            IntegrationPoint &intp = ir.IntPoint(ip);
            intp.x = root_point.x + ir2.IntPoint(ip).x * length;
            intp.weight = ir2.IntPoint(ip).weight * length;
         }
      }
   }
   else if (value0 <= -tol_sign || value1 <= -tol_sign)
   {
      for (int ip = 0; ip < ir.GetNPoints(); ip++)
      {
         IntegrationPoint &intp = ir.IntPoint(ip);
         intp.x = ir2.IntPoint(ip).x;
         intp.weight = 0.;
      }
   }
   else
   {
      ir = ir2;
   }
}

void MomentFittingIntRules::ComputeSurfaceWeights2D(ElementTransformation& Tr)
{
   int elem = Tr.ElementNo;
   const Mesh* mesh = Tr.mesh;

   const Element* me = mesh->GetElement(elem);
   IsoparametricTransformation Trafo;
   mesh->GetElementTransformation(elem, &Trafo);

   DenseMatrix Mat(nBasis, ir.GetNPoints());
   Mat = 0.;
   Vector RHS(nBasis);
   RHS = 0.;
   Vector ElemWeights(ir.GetNPoints());
   ElemWeights = 0.;

   bool element_int = false;
   bool interior = true;
   Array<bool> edge_int;

   DenseMatrix PointA(me->GetNEdges(), Trafo.GetSpaceDim());
   DenseMatrix PointB(me->GetNEdges(), Trafo.GetSpaceDim());
   Vector edgelength(me->GetNEdges());

   Array<int> verts;
   mesh->GetElementVertices(elem, verts);

   // find the edges that are intersected by the surface and inside the area
   for (int edge = 0; edge < me->GetNEdges(); edge++)
   {
      enum class Layout {inside, intersected, outside};
      Layout layout;

      const int* vert = me->GetEdgeVertices(edge);
      Vector pointA(Trafo.GetSpaceDim());
      Vector pointB(Trafo.GetSpaceDim());
      for (int d = 0; d < Trafo.GetSpaceDim(); d++)
      {
         pointA(d) = (Trafo.mesh->GetVertex(verts[vert[0]]))[d];
         pointB(d) = (Trafo.mesh->GetVertex(verts[vert[1]]))[d];
      }
      Vector edgevec(Trafo.GetSpaceDim());
      subtract(pointA, pointB, edgevec);
      edgelength(edge) = edgevec.Norml2();

      IntegrationPoint ipA;
      Trafo.TransformBack(pointA, ipA);
      IntegrationPoint ipB;
      Trafo.TransformBack(pointB, ipB);

      if (Eval(Trafo, ipA) < -tol_sign
          || Eval(Trafo, ipB) < -tol_sign)
      {
         interior = false;
      }

      if (Eval(Trafo, ipA) > -tol_sign
          && Eval(Trafo, ipB) > -tol_sign)
      {
         layout = Layout::inside;
      }
      else if (Eval(Trafo, ipA) > tol_cross
               && Eval(Trafo, ipB) <= 0.)
      {
         layout = Layout::intersected;
      }
      else if (Eval(Trafo, ipA) <= 0.
               && Eval(Trafo, ipB) > tol_cross)
      {
         layout = Layout::intersected;
         Vector temp(pointA.Size());
         temp = pointA;
         pointA = pointB;
         pointB = temp;
      }
      else
      {
         layout = Layout::outside;
      }

      // Store the end points of the (1D) intersected edge.
      if (layout == Layout::intersected)
      {
         Vector root(pointA.Size());
         if (!FindBracketedRoot(Trafo, pointA, pointB, root))
         {
            ir.SetSize(0);
            return;
         }
         pointB = root;
      }
      PointA.SetRow(edge, pointA);
      PointB.SetRow(edge, pointB);

      if ((layout == Layout::inside || layout == Layout::intersected))
      {
         edge_int.Append(true);
      }
      else
      {
         edge_int.Append(false);
      }
   }

   // Integrate over the 1D edges.
   for (int edge = 0; edge < me->GetNEdges(); edge++)
   {
      if (edge_int[edge] && !interior)
      {
         Vector point0(Trafo.GetSpaceDim());
         Vector point1(Trafo.GetSpaceDim());
         PointA.GetRow(edge, point0);
         PointB.GetRow(edge, point1);

         element_int = true;

         const IntegrationRule *ir2 = &IntRules.Get(Geometry::SEGMENT,
                                                    2*Order+1);

         Vector normal(Trafo.GetDimension());
         normal = 0.;
         if (edge == 0 || edge == 2)
         {
            normal(1) = 1.;
         }
         if (edge == 1 || edge == 3)
         {
            normal(0) = 1.;
         }
         if (edge == 0 || edge == 3)
         {
            normal *= -1.;
         }

         for (int ip = 0; ip < ir2->GetNPoints(); ip++)
         {
            Vector dist(Trafo.GetSpaceDim());
            dist = point1;
            dist -= point0;

            Vector point(Trafo.GetSpaceDim());
            point = dist;
            point *= ir2->IntPoint(ip).x;
            point += point0;

            IntegrationPoint intpoint;
            Trafo.TransformBack(point, intpoint);
            Trafo.SetIntPoint(&intpoint);
            DenseMatrix shapes;
            OrthoBasis2D(intpoint, shapes);
            Vector grad(Trafo.GetDimension());

            for (int dof = 0; dof < nBasis; dof++)
            {
               shapes.GetRow(dof, grad);
               RHS(dof) -= (grad * normal) * ir2->IntPoint(ip).weight
                           * dist.Norml2() / edgelength(edge);
            }
         }
      }
   }

   // do integration over the area for integral over interface
   if (element_int && !interior)
   {
      mesh->GetElementTransformation(elem, &Trafo);
      Vector normal(Trafo.GetDimension());

      for (int ip = 0; ip < ir.GetNPoints(); ip++)
      {
         if (!EvalUnitNormal(Trafo, ir.IntPoint(ip), normal))
         {
            ir.SetSize(0);
            return;
         }

         DenseMatrix shapes;
         OrthoBasis2D(ir.IntPoint(ip), shapes);

         for (int dof = 0; dof < nBasis; dof++)
         {
            Vector grad(Trafo.GetSpaceDim());
            shapes.GetRow(dof, grad);
            Mat(dof, ip) =  (grad * normal);
         }
      }

      // solve the underdetermined linear system
      Vector temp(nBasis);
      Vector temp2(ir.GetNPoints());
      DenseMatrixSVD SVD(Mat, 'A', 'A');
      SVD.Eval(Mat);
      SVD.LeftSingularvectors().MultTranspose(RHS, temp);
      temp2 = 0.;
      for (int i = 0; i < nBasis; i++)
      {
         if (SVD.Singularvalue(i) > tol_svd)
         {
            temp2(i) = temp(i) / SVD.Singularvalue(i);
         }
      }
      SVD.RightSingularvectors().MultTranspose(temp2, ElemWeights);
   }

   // save the weights
   for (int ip = 0; ip < ir.GetNPoints(); ip++)
   {
      IntegrationPoint& intp = ir.IntPoint(ip);
      intp.weight = ElemWeights(ip);
   }

   mesh->GetElementTransformation(elem, &Trafo);
}

void MomentFittingIntRules::ComputeVolumeWeights2D(ElementTransformation& Tr,
                                                   const IntegrationRule* sir)
{
   int elem = Tr.ElementNo;
   const Mesh* mesh = Tr.mesh;

   const Element* me = mesh->GetElement(elem);
   IsoparametricTransformation Trafo;
   mesh->GetElementTransformation(elem, &Trafo);

   Vector RHS(nBasisVolume);
   RHS = 0.;
   Vector ElemWeights(ir.GetNPoints());
   ElemWeights = 0.;

   bool element_int = false;
   bool interior = true;
   Array<bool> edge_int;

   DenseMatrix PointA(me->GetNEdges(), Trafo.GetSpaceDim());
   DenseMatrix PointB(me->GetNEdges(), Trafo.GetSpaceDim());
   Vector edgelength(me->GetNEdges());

   Array<int> verts;
   mesh->GetElementVertices(elem, verts);

   // find the edges that are intersected by the surface and inside the area.
   for (int edge = 0; edge < me->GetNEdges(); edge++)
   {
      enum class Layout {inside, intersected, outside};
      Layout layout;

      const int* vert = me->GetEdgeVertices(edge);
      Vector pointA(Trafo.GetSpaceDim());
      Vector pointB(Trafo.GetSpaceDim());
      for (int d = 0; d < Trafo.GetSpaceDim(); d++)
      {
         pointA(d) = (Trafo.mesh->GetVertex(verts[vert[0]]))[d];
         pointB(d) = (Trafo.mesh->GetVertex(verts[vert[1]]))[d];
      }
      Vector edgevec(Trafo.GetSpaceDim());
      subtract(pointA, pointB, edgevec);
      edgelength(edge) = edgevec.Norml2();

      IntegrationPoint ipA;
      Trafo.TransformBack(pointA, ipA);
      IntegrationPoint ipB;
      Trafo.TransformBack(pointB, ipB);

      if (Eval(Trafo, ipA) < -tol_sign ||
          Eval(Trafo, ipB) < -tol_sign)
      {
         interior = false;
      }

      if (Eval(Trafo, ipA) > -tol_sign &&
          Eval(Trafo, ipB) > -tol_sign)
      {
         layout = Layout::inside;
      }
      else if (Eval(Trafo, ipA) > tol_cross && Eval(Trafo, ipB) <= 0.)
      {
         layout = Layout::intersected;
      }
      else if (Eval(Trafo, ipA) <= 0.0 && Eval(Trafo, ipB) > tol_cross)
      {
         layout = Layout::intersected;
         Vector temp(pointA.Size());
         temp = pointA;
         pointA = pointB;
         pointB = temp;
      }
      else
      {
         layout = Layout::outside;
      }

      if (layout == Layout::intersected)
      {
         Vector root(pointA.Size());
         if (!FindBracketedRoot(Trafo, pointA, pointB, root))
         {
            ir.SetSize(0);
            return;
         }
         pointB = root;
      }

      PointA.SetRow(edge, pointA);
      PointB.SetRow(edge, pointB);

      if ((layout == Layout::inside || layout == Layout::intersected))
      {
         edge_int.Append(true);
      }
      else
      {
         edge_int.Append(false);
      }
   }

   // do the integration over the edges
   for (int edge = 0; edge < me->GetNEdges(); edge++)
   {
      // Prescribed points require boundary moments for a full element too.
      if (edge_int[edge] && (interior == false || fixed_points))
      {
         Vector point0(Trafo.GetSpaceDim());
         Vector point1(Trafo.GetSpaceDim());
         PointA.GetRow(edge, point0);
         PointB.GetRow(edge, point1);

         element_int = true;

         const IntegrationRule *ir2 = &IntRules.Get(Geometry::SEGMENT,
                                                    2*Order+1);
         Vector normal(Trafo.GetDimension());
         normal = 0.;
         if (edge == 0 || edge == 2)
         {
            normal(1) = 1.;
         }
         if (edge == 1 || edge == 3)
         {
            normal(0) = 1.;
         }
         if (edge == 0 || edge == 3)
         {
            normal *= -1.;
         }

         for (int ip = 0; ip < ir2->GetNPoints(); ip++)
         {
            Vector dist(Trafo.GetSpaceDim());
            dist = point1;
            dist -= point0;

            Vector point(Trafo.GetSpaceDim());
            point = dist;
            point *= ir2->IntPoint(ip).x;
            point += point0;

            IntegrationPoint intpoint;
            Trafo.TransformBack(point, intpoint);
            DenseMatrix shapes;
            BasisAD2D(intpoint, shapes);
            Vector adiv(Trafo.GetDimension());

            for (int dof = 0; dof < nBasisVolume; dof++)
            {
               shapes.GetRow(dof, adiv);
               RHS(dof) += (adiv * normal) * ir2->IntPoint(ip).weight
                           * dist.Norml2() / edgelength(edge);
            }
         }
      }
   }

   // Integrate over the interface using the already computed surface rule, and
   // solve the linear system for the weights.
   // Prescribed points require fitting even when the element is full.
   if (element_int && (interior == false || fixed_points))
   {
      mesh->GetElementTransformation(elem, &Trafo);
      Vector normal(Trafo.GetDimension());

      for (int ip = 0; interior == false && ip < sir->GetNPoints(); ip++)
      {
         if (!EvalUnitNormal(Trafo, sir->IntPoint(ip), normal))
         {
            ir.SetSize(0);
            return;
         }

         DenseMatrix shapes;
         BasisAD2D(sir->IntPoint(ip), shapes);

         for (int dof = 0; dof < nBasisVolume; dof++)
         {
            Vector adiv(2);
            shapes.GetRow(dof, adiv);
            RHS(dof) += (adiv * normal) * sir->IntPoint(ip).weight;
         }
      }

      // Solve the underdetermined linear system.
      Vector temp(nBasisVolume), temp2(ir.GetNPoints());
      temp2 = 0.;
      VolumeSVD->LeftSingularvectors().MultTranspose(RHS, temp);
      for (int i = 0; i < nBasisVolume; i++)
      {
         if (VolumeSVD->Singularvalue(i) > tol_svd)
         {
            temp2(i) = temp(i) / VolumeSVD->Singularvalue(i);
         }
         else { temp(i) = 0.0; }
      }
      Vector residual(nBasisVolume);
      VolumeSVD->LeftSingularvectors().Mult(temp, residual);
      residual -= RHS;
      const real_t relative_residual =
         residual.Normlinf() / std::max(real_t(1), RHS.Normlinf());
      if (!std::isfinite(relative_residual) ||
          relative_residual > std::sqrt(std::numeric_limits<real_t>::epsilon()))
      {
         ir.SetSize(0);
         return;
      }
      VolumeSVD->RightSingularvectors().MultTranspose(temp2, ElemWeights);
   }

   for (int ip = 0; ip < ir.GetNPoints(); ip++)
   {
      IntegrationPoint& intp = ir.IntPoint(ip);
      intp.weight = ElemWeights(ip);
   }

   // Fully inside the subdomain,  standard positions -> standard integration.
   if (interior && fixed_points == nullptr)
   {
      int qorder = 0;
      IntegrationRules irs(0, Quadrature1D::GaussLegendre);
      IntegrationRule ir2 = irs.Get(Trafo.GetGeometryType(), qorder);
      for (; ir2.GetNPoints() < ir.GetNPoints(); qorder++)
      {
         ir2 = irs.Get(Trafo.GetGeometryType(), qorder);
      }
      ir = ir2;
   }

   mesh->GetElementTransformation(elem, &Trafo);
}

void MomentFittingIntRules::ComputeSurfaceWeights3D(ElementTransformation& Tr)
{
   ComputeFaceWeights(Tr);
   if (!ir.GetNPoints()) { return; }

   int elem = Tr.ElementNo;
   const Mesh* mesh = Tr.mesh;

   const Element* me = mesh->GetElement(elem);
   IsoparametricTransformation Trafo;
   mesh->GetElementTransformation(elem, &Trafo);

   DenseMatrix Mat(nBasis, ir.GetNPoints());
   Mat = 0.;
   Vector RHS(nBasis);
   RHS = 0.;
   Vector ElemWeights(ir.GetNPoints());
   ElemWeights = 0.;

   // Does the element have a positive vertex?
   bool element_int = false;
   // Are all element vertices positive?
   bool interior = true;

   Array<int> verts;
   mesh->GetElementVertices(elem, verts);

   for (int face = 0; face < me->GetNFaces(); face++)
   {
      const int* vert = me->GetFaceVertices(face);
      Vector pointA(Trafo.GetSpaceDim());
      Vector pointB(Trafo.GetSpaceDim());
      Vector pointC(Trafo.GetSpaceDim());
      Vector pointD(Trafo.GetSpaceDim());
      for (int d = 0; d < Trafo.GetSpaceDim(); d++)
      {
         pointA(d) = (Trafo.mesh->GetVertex(verts[vert[0]]))[d];
         pointB(d) = (Trafo.mesh->GetVertex(verts[vert[1]]))[d];
         pointC(d) = (Trafo.mesh->GetVertex(verts[vert[2]]))[d];
         pointD(d) = (Trafo.mesh->GetVertex(verts[vert[3]]))[d];
      }

      IntegrationPoint ipA;
      Trafo.TransformBack(pointA, ipA);
      IntegrationPoint ipB;
      Trafo.TransformBack(pointB, ipB);
      IntegrationPoint ipC;
      Trafo.TransformBack(pointC, ipC);
      IntegrationPoint ipD;
      Trafo.TransformBack(pointD, ipD);

      if (Eval(Trafo, ipA) < -tol_sign
          || Eval(Trafo, ipB) < -tol_sign
          || Eval(Trafo, ipC) < -tol_sign
          || Eval(Trafo, ipD) < -tol_sign)
      {
         interior = false;
      }

      if (Eval(Trafo, ipA) > -tol_sign
          || Eval(Trafo, ipB) > -tol_sign
          || Eval(Trafo, ipC) > -tol_sign
          || Eval(Trafo, ipD) > -tol_sign)
      {
         element_int = true;
      }

      Array<int> faces;
      Array<int> cor;
      mesh->GetElementFaces(elem, faces, cor);

      IsoparametricTransformation Tr1, Tr2;
      FaceElementTransformations FTrans;
      Trafo.mesh->GetFaceElementTransformations(faces[face], FTrans, Tr1, Tr2);
      FTrans.SetIntPoint(&(FaceIP[0]));

      Vector normal(Trafo.GetDimension());
      normal = 0.;
      if (face == 0 || face == 5)
      {
         normal(2) = 1.;
      }
      if (face == 1 || face == 3)
      {
         normal(1) = 1.;
      }
      if (face == 2 || face == 4)
      {
         normal(0) = 1.;
      }
      if (face == 0 || face == 1 || face == 4)
      {
         normal *= -1.;
      }

      for (int ip = 0; ip < FaceIP.Size(); ip++)
      {
         DenseMatrix shape;
         Vector point(3);
         IntegrationPoint ipoint;
         FTrans.Transform(FaceIP[ip], point);
         Trafo.TransformBack(point, ipoint);
         OrthoBasis3D(ipoint, shape);

         for (int dof = 0; dof < nBasis; dof++)
         {
            Vector grad(Trafo.GetSpaceDim());
            shape.GetRow(dof, grad);
            RHS(dof) -= (grad * normal) * FaceWeights(ip, faces[face]);
         }
      }
   }

   // If the element is intersected, form the matrix and solve for the weights.
   if (element_int && interior == false)
   {
      mesh->GetElementTransformation(elem, &Trafo);
      Vector normal(Trafo.GetDimension());

      // Form the matrix.
      for (int ip = 0; ip < ir.GetNPoints(); ip++)
      {
         if (!EvalUnitNormal(Trafo, ir.IntPoint(ip), normal))
         {
            ir.SetSize(0);
            return;
         }

         DenseMatrix shapes;
         OrthoBasis3D(ir.IntPoint(ip), shapes);

         for (int dof = 0; dof < nBasis; dof++)
         {
            Vector grad(Trafo.GetSpaceDim());
            shapes.GetRow(dof, grad);
            Mat(dof, ip) =  (grad * normal);
         }
      }

      // solve the underdetermined linear system
      Vector temp(nBasis);
      Vector temp2(ir.GetNPoints());
      DenseMatrixSVD SVD(Mat, 'A', 'A');
      SVD.Eval(Mat);
      SVD.LeftSingularvectors().MultTranspose(RHS, temp);
      temp2 = 0.;
      for (int i = 0; i < nBasis; i++)
      {
         if (SVD.Singularvalue(i) > tol_svd)
         {
            temp2(i) = temp(i) / SVD.Singularvalue(i);
         }
      }
      SVD.RightSingularvectors().MultTranspose(temp2, ElemWeights);
   }

   // scale the weights
   for (int ip = 0; ip < ir.GetNPoints(); ip++)
   {
      IntegrationPoint& intp = ir.IntPoint(ip);
      intp.weight = ElemWeights(ip);
   }

   mesh->GetElementTransformation(elem, &Trafo);
}

void MomentFittingIntRules::ComputeVolumeWeights3D(ElementTransformation& Tr,
                                                   const IntegrationRule* sir)
{
   Order++;
   ComputeFaceWeights(Tr);
   Order--;
   if (!ir.GetNPoints()) { return; }

   int elem = Tr.ElementNo;
   const Mesh* mesh = Tr.mesh;

   const Element* me = mesh->GetElement(elem);
   IsoparametricTransformation Trafo;
   mesh->GetElementTransformation(elem, &Trafo);

   Vector RHS(nBasisVolume);
   RHS = 0.;
   Vector ElemWeights(ir.GetNPoints());
   ElemWeights = 0.;

   // Does the element have a positive vertex?
   bool element_int = false;
   // Are all element vertices positive?
   bool interior = true;

   Array<int> verts;
   mesh->GetElementVertices(elem, verts);

   for (int face = 0; face < me->GetNFaces(); face++)
   {
      const int* vert = me->GetFaceVertices(face);
      Vector pointA(Trafo.GetSpaceDim());
      Vector pointB(Trafo.GetSpaceDim());
      Vector pointC(Trafo.GetSpaceDim());
      Vector pointD(Trafo.GetSpaceDim());
      for (int d = 0; d < Trafo.GetSpaceDim(); d++)
      {
         pointA(d) = (Trafo.mesh->GetVertex(verts[vert[0]]))[d];
         pointB(d) = (Trafo.mesh->GetVertex(verts[vert[1]]))[d];
         pointC(d) = (Trafo.mesh->GetVertex(verts[vert[2]]))[d];
         pointD(d) = (Trafo.mesh->GetVertex(verts[vert[3]]))[d];
      }

      IntegrationPoint ipA;
      Trafo.TransformBack(pointA, ipA);
      IntegrationPoint ipB;
      Trafo.TransformBack(pointB, ipB);
      IntegrationPoint ipC;
      Trafo.TransformBack(pointC, ipC);
      IntegrationPoint ipD;
      Trafo.TransformBack(pointD, ipD);

      if (Eval(Trafo, ipA) < -tol_sign
          || Eval(Trafo, ipB) < -tol_sign
          || Eval(Trafo, ipC) < -tol_sign
          || Eval(Trafo, ipD) < -tol_sign)
      {
         interior = false;
      }

      if (Eval(Trafo, ipA) > -tol_sign
          || Eval(Trafo, ipB) > -tol_sign
          || Eval(Trafo, ipC) > -tol_sign
          || Eval(Trafo, ipD) > -tol_sign)
      {
         element_int = true;
      }

      Array<int> faces;
      Array<int> cor;
      mesh->GetElementFaces(elem, faces, cor);

      IsoparametricTransformation Tr1, Tr2;
      FaceElementTransformations FTrans;
      Trafo.mesh->GetFaceElementTransformations(faces[face], FTrans, Tr1, Tr2);

      FTrans.SetIntPoint(&(FaceIP[0]));

      Vector normal(Trafo.GetDimension());
      normal = 0.;
      if (face == 0 || face == 5)
      {
         normal(2) = 1.;
      }
      if (face == 1 || face == 3)
      {
         normal(1) = 1.;
      }
      if (face == 2 || face == 4)
      {
         normal(0) = 1.;
      }
      if (face == 0 || face == 1 || face == 4)
      {
         normal *= -1.;
      }

      for (int ip = 0; ip < FaceIP.Size(); ip++)
      {
         DenseMatrix shape;
         Vector point(3);
         IntegrationPoint ipoint;
         FTrans.Transform(FaceIP[ip], point);
         Trafo.TransformBack(point, ipoint);
         BasisAD3D(ipoint, shape);

         for (int dof = 0; dof < nBasisVolume; dof++)
         {
            Vector adiv(Trafo.GetSpaceDim());
            shape.GetRow(dof, adiv);
            RHS(dof) += (adiv * normal) * FaceWeights(ip, faces[face]);
         }
      }
   }

   // If the element is intersected, integrate over the cut surface (using the
   // already computed rule) and solve the matrix for the weights.
   // Prescribed points require fitting even when the element is full.
   if (element_int && (interior == false || fixed_points))
   {
      mesh->GetElementTransformation(elem, &Trafo);
      Vector normal(Trafo.GetDimension());

      // Integrate over the cut surface using the already computed rule.
      for (int ip = 0; interior == false && ip < sir->GetNPoints(); ip++)
      {
         if (!EvalUnitNormal(Trafo, sir->IntPoint(ip), normal))
         {
            ir.SetSize(0);
            return;
         }

         DenseMatrix shapes;
         BasisAD3D(sir->IntPoint(ip), shapes);

         for (int dof = 0; dof < nBasisVolume; dof++)
         {
            Vector adiv(Trafo.GetSpaceDim());
            shapes.GetRow(dof, adiv);
            RHS(dof) +=  (adiv * normal) * sir->IntPoint(ip).weight;
         }
      }

      // solve the underdetermined linear system
      Vector temp(nBasisVolume);
      Vector temp2(ir.GetNPoints());
      VolumeSVD->LeftSingularvectors().MultTranspose(RHS, temp);
      temp2 = 0.;
      for (int i = 0; i < nBasisVolume; i++)
      {
         if (VolumeSVD->Singularvalue(i) > tol_svd)
         {
            temp2(i) = temp(i) / VolumeSVD->Singularvalue(i);
         }
         else { temp(i) = 0.0; }
      }
      Vector residual(nBasisVolume);
      VolumeSVD->LeftSingularvectors().Mult(temp, residual);
      residual -= RHS;
      const real_t relative_residual =
         residual.Normlinf() / std::max(real_t(1), RHS.Normlinf());
      if (!std::isfinite(relative_residual) ||
          relative_residual > std::sqrt(std::numeric_limits<real_t>::epsilon()))
      {
         ir.SetSize(0);
         return;
      }
      VolumeSVD->RightSingularvectors().MultTranspose(temp2, ElemWeights);
   }

   // scale the weights
   for (int ip = 0; ip < ir.GetNPoints(); ip++)
   {
      IntegrationPoint& intp = ir.IntPoint(ip);
      intp.weight = ElemWeights(ip);
   }

   // Fully inside the subdomain,  standard positions -> standard integration.
   if (interior && fixed_points == nullptr)
   {
      int qorder = 0;
      IntegrationRules irs(0, Quadrature1D::GaussLegendre);
      IntegrationRule ir2 = irs.Get(Trafo.GetGeometryType(), qorder);
      for (; ir2.GetNPoints() < ir.GetNPoints(); qorder++)
      {
         ir2 = irs.Get(Trafo.GetGeometryType(), qorder);
      }
      ir = ir2;
   }

   mesh->GetElementTransformation(elem, &Trafo);
}

void MomentFittingIntRules::DivFreeBasis2D(const IntegrationPoint& ip,
                                           DenseMatrix& shape)
{
   shape.SetSize(nBasis, 2);

   Vector X(2);
   X(0) = -1. + 2. * ip.x;
   X(1) = -1. + 2. * ip.y;

   for (int c = 0; c <= Order; c++)
   {
      Vector a(2);
      a = 0.;
      a(1) = pow(X(0), (real_t)(c));

      Vector b(2);
      b = 0.;
      b(0) = pow(X(1), (real_t)(c));

      shape.SetRow(2 * c, a);
      shape.SetRow(2 * c + 1, b);
   }

   Poly_1D poly;
   int count = 2 * Order+ 2;
   for (int c = 1; c <= Order; c++)
   {
      const int* factorial = poly.Binom(c);
      for (int expo = c; expo > 0; expo--)
      {
         Vector a(2);
         a(0) = (real_t)(factorial[expo]) * pow(X(0), (real_t)(expo))
                *  pow(X(1), (real_t)(c - expo));
         a(1) = -1. * (real_t)(factorial[expo - 1])
                * pow(X(0), (real_t)(expo - 1))
                * pow(X(1), (real_t)(c - expo + 1));

         shape.SetRow(count, a);
         count++;
      }
   }
}

void MomentFittingIntRules::OrthoBasis2D(const IntegrationPoint& ip,
                                         DenseMatrix& shape)
{
   const IntegrationRule *ir_ = &IntRules.Get(Geometry::SQUARE, 2*Order+1);

   shape.SetSize(nBasis, 2);

   // evaluate basis in the point
   DenseMatrix preshape(nBasis, 2);
   DivFreeBasis2D(ip, shape);

   // evaluate basis for quadrature points
   DenseTensor shapeMFN(nBasis, 2, ir_->GetNPoints());
   for (int p = 0; p < ir_->GetNPoints(); p++)
   {
      DenseMatrix shapeN(nBasis, 2);
      DivFreeBasis2D(ir_->IntPoint(p), shapeN);
      for (int i = 0; i < nBasis; i++)
         for (int j = 0; j < 2; j++)
         {
            shapeMFN(i, j, p) = shapeN(i, j);
         }
   }

   // do modified Gram-Schmidt orthogonalization
   for (int count = 1; count < nBasis; count++)
   {
      mGSStep(shape, shapeMFN, count);
   }
}

void MomentFittingIntRules::OrthoBasis3D(const IntegrationPoint& ip,
                                         DenseMatrix& shape)
{
   Vector X(3);
   X(0) = -1. + 2. * ip.x;
   X(1) = -1. + 2. * ip.y;
   X(2) = -1. + 2. * ip.z;

   DivFreeBasis::GetDivFree3DBasis(X, shape, Order);
}

void MomentFittingIntRules::mGSStep(DenseMatrix& shape, DenseTensor& shapeMFN,
                                    int step)
{
   const IntegrationRule *ir_ = &IntRules.Get(Geometry::SQUARE, 2*Order+1);

   for (int count = step; count < shape.Height(); count++)
   {
      real_t den = 0.;
      real_t num = 0.;

      for (int ip = 0; ip < ir_->GetNPoints(); ip++)
      {
         Vector u(2);
         Vector v(2);

         shapeMFN(ip).GetRow(count, u);
         shapeMFN(ip).GetRow(step - 1, v);

         den += v * v * ir_->IntPoint(ip).weight;
         num += u * v * ir_->IntPoint(ip).weight;
      }

      real_t coeff = num / den;

      Vector s(2);
      Vector t(2);
      shape.GetRow(step - 1, s);
      shape.GetRow(count, t);
      s *= coeff;
      t += s;
      shape.SetRow(count, t);

      for (int ip = 0; ip < ir_->GetNPoints(); ip++)
      {
         shapeMFN(ip).GetRow(step - 1, s);
         shapeMFN(ip).GetRow(count, t);
         s *= coeff;
         t += s;
         shapeMFN(ip).SetRow(count, t);
      }
   }
}

void MomentFittingIntRules::Basis2D(const IntegrationPoint& ip, Vector& shape)
{
   shape.SetSize(nBasisVolume);

   Vector X(2);
   X(0) = -1. + 2. * ip.x;
   X(1) = -1. + 2. * ip.y;

   int count = 0;
   for (int c = 0; c <= Order; c++)
   {
      for (int expo = 0; expo <= c; expo++)
      {
         shape(count) = pow(X(0), (real_t)(expo))
                        * pow(X(1), (real_t)(c - expo));
         count++;
      }
   }
}

void MomentFittingIntRules::BasisAD2D(const IntegrationPoint& ip,
                                      DenseMatrix& shape)
{
   shape.SetSize(nBasisVolume, 2);

   Vector X(2);
   X(0) = -1. + 2. * ip.x;
   X(1) = -1. + 2. * ip.y;

   int count = 0;
   for (int c = 0; c <= Order; c++)
   {
      for (int expo = 0; expo <= c; expo++)
      {
         shape(count, 0) = .25 * pow(X(0), (real_t)(expo + 1))
                           * pow(X(1), (real_t)(c - expo))
                           / (real_t)(expo + 1);
         shape(count, 1) = .25 * pow(X(0), (real_t)(expo))
                           * pow(X(1), (real_t)(c - expo + 1))
                           / (real_t)(c - expo + 1);
         count++;
      }
   }
}

void MomentFittingIntRules::Basis3D(const IntegrationPoint& ip, Vector& shape)
{
   shape.SetSize(nBasisVolume);

   Vector X(3);
   X(0) = -1. + 2. * ip.x;
   X(1) = -1. + 2. * ip.y;
   X(2) = -1. + 2. * ip.z;

   int count = 0;
   for (int c = 0; c <= Order; c++)
      for (int expo = 0; expo <= c; expo++)
         for (int expo2 = 0; expo2 <= c - expo; expo2++)
         {
            shape(count) = pow(X(0), (real_t)(expo))
                           * pow(X(1), (real_t)(expo2))
                           * pow(X(2), (real_t)(c - expo - expo2));
            count++;
         }
}

void MomentFittingIntRules::BasisAD3D(const IntegrationPoint& ip,
                                      DenseMatrix& shape)
{
   shape.SetSize(nBasisVolume, 3);

   Vector X(3);
   X(0) = -1. + 2. * ip.x;
   X(1) = -1. + 2. * ip.y;
   X(2) = -1. + 2. * ip.z;

   int count = 0;
   for (int c = 0; c <= Order; c++)
      for (int expo = 0; expo <= c; expo++)
         for (int expo2 = 0; expo2 <= c - expo; expo2++)
         {
            shape(count, 0) = pow(X(0), (real_t)(expo + 1))
                              * pow(X(1), (real_t)(expo2))
                              * pow(X(2), (real_t)(c - expo - expo2))
                              / (6. * (real_t)(expo + 1));
            shape(count, 1) = pow(X(0), (real_t)(expo))
                              * pow(X(1), (real_t)(expo2 + 1))
                              * pow(X(2), (real_t)(c - expo - expo2))
                              / (6. * (real_t)(expo2 + 1));
            shape(count, 2) = pow(X(0), (real_t)(expo))
                              * pow(X(1), (real_t)(expo2))
                              * pow(X(2), (real_t)(c - expo - expo2 + 1))
                              / (6. * (real_t)(c - expo - expo2 + 1));
            count++;
         }
}

void MomentFittingIntRules::Clear()
{
   dim = -1;
   nBasis = -1;
   nBasisVolume = -1;
   delete VolumeSVD;
   VolumeSVD = NULL;
   FaceIP.DeleteAll();
   FaceWeights = 0.;
   FaceWeightsComp = 0.;
}

void MomentFittingIntRules::GetSurfaceIntegrationRule(ElementTransformation& Tr,
                                                      IntegrationRule& result)
{
   if (nBasis == -1 || dim != Tr.GetDimension())
   {
      Clear();
      InitSurface(Order, Tr);
   }

   if (Tr.GetDimension() == 3)
   {
      FaceIP.DeleteAll();
      FaceWeights = 0.;
      FaceWeightsComp = 0.;
   }

   if (Tr.GetDimension() == 1)
   {
      ComputeSurfaceWeights1D(Tr);
   }
   else if (Tr.GetDimension() == 2)
   {
      ComputeSurfaceWeights2D(Tr);
   }
   else if (Tr.GetDimension() == 3)
   {
      ComputeSurfaceWeights3D(Tr);
   }

   result.SetSize(ir.GetNPoints());
   for (int ip = 0; ip < ir.GetNPoints(); ip++)
   {
      result.IntPoint(ip).index = ip;
      IntegrationPoint &intp = result.IntPoint(ip);
      intp.x = ir.IntPoint(ip).x;
      intp.y = ir.IntPoint(ip).y;
      intp.z = ir.IntPoint(ip).z;
      intp.weight = ir.IntPoint(ip).weight;
   }
}

void MomentFittingIntRules::GetVolumeIntegrationRule(ElementTransformation& Tr,
                                                     IntegrationRule& result,
                                                     const IntegrationRule* sir)
{
   if (nBasis == -1 || nBasisVolume == -1 || dim != Tr.GetDimension())
   {
      Clear();
      InitVolume(Order, Tr);
   }

   if (Tr.GetDimension() == 3)
   {
      FaceIP.DeleteAll();
      FaceWeights = 0.;
      FaceWeightsComp = 0.;
   }

   IntegrationRule SIR;

   if (Tr.GetDimension() == 1)
   {
      Clear();
      InitVolume(Order, Tr);
   }
   else if (sir == NULL || sir->GetOrder() - 1 != ir.GetOrder())
   {
      if (fixed_points)
      {
         MomentFittingIntRules surface_rules(
            Order + 1, level_set, level_set_sign);
         surface_rules.GetSurfaceIntegrationRule(Tr, SIR);
      }
      else
      {
         Order++;
         GetSurfaceIntegrationRule(Tr, SIR);
         Order--;
      }
   }
   else { SIR = *sir; }

   if (Tr.GetDimension() > 1 && !SIR.GetNPoints())
   {
      ir.SetSize(0);
      result.SetSize(0);
      return;
   }

   if (Tr.GetDimension() == 1)
   {
      ComputeVolumeWeights1D(Tr);
   }
   else if (Tr.GetDimension() == 2)
   {
      ComputeVolumeWeights2D(Tr, &SIR);
   }
   else if (Tr.GetDimension() == 3)
   {
      ComputeVolumeWeights3D(Tr, &SIR);
   }

   result.SetSize(ir.GetNPoints());
   for (int ip = 0; ip < ir.GetNPoints(); ip++)
   {
      result.IntPoint(ip).index = ip;
      IntegrationPoint &intp = result.IntPoint(ip);
      intp.x = ir.IntPoint(ip).x;
      intp.y = ir.IntPoint(ip).y;
      intp.z = ir.IntPoint(ip).z;
      intp.weight = ir.IntPoint(ip).weight;
   }
}

#endif // MFEM_USE_LAPACK

namespace
{

#ifdef MFEM_USE_LAPACK
CutQuadratureReport MomentFailure(CutQuadratureReport::Status status,
                                  const std::string &message)
{ return {status, message}; }

Mesh ReferenceMesh(Geometry::Type geometry)
{
   if (geometry == Geometry::SEGMENT)
   { return Mesh::MakeCartesian1D(1); }
   if (geometry == Geometry::SQUARE)
   {
      return Mesh::MakeCartesian2D(1, 1, Element::QUADRILATERAL,
                                   true, 1.0, 1.0);
   }
   return Mesh::MakeCartesian3D(1, 1, 1, Element::HEXAHEDRON,
                                1.0, 1.0, 1.0);
}

int SurfaceBasisSize(Geometry::Type geometry, int order)
{
   if (geometry == Geometry::SEGMENT) { return 1; }
   if (geometry == Geometry::SQUARE)
   { return 2*(order + 1) + order*(order + 1)/2; }
   static const int sizes[] = {3, 11, 26, 50, 85, 133, 196, 276};
   return sizes[std::min(order, 7)];
}

bool HasNonzeroWeight(const IntegrationRule &rule)
{
   for (int index = 0; index < rule.GetNPoints(); ++index)
   { if (rule.IntPoint(index).weight != 0.0) { return true; } }
   return false;
}

// Match the vertex-sign convention used by the legacy volume construction.
bool IsFullMomentVolume(const ReferenceLevelSet &level_set,
                        CutDomain::LevelSetSign sign,
                        Geometry::Type geometry)
{
   const real_t multiplier = sign == CutDomain::LevelSetSign::Negative ?
                             -1.0 : 1.0;
   const IntegrationRule &vertices = *Geometries.GetVertices(geometry);
   for (int index = 0; index < vertices.GetNPoints(); ++index)
   {
      if (multiplier * level_set.Eval(vertices.IntPoint(index)) <=
          -tol_sign)
      {
         return false;
      }
   }
   return true;
}

// Detect enclosed sign changes that the edge-based moment method cannot find.
bool HasUnresolvedInteriorSign(const ReferenceLevelSet &level_set,
                               Geometry::Type geometry)
{
   const real_t tol = tol_sign;
   const IntegrationRule &vertices = *Geometries.GetVertices(geometry);
   bool positive = true;
   bool negative = true;
   for (int index = 0; index < vertices.GetNPoints(); ++index)
   {
      const real_t value = level_set.Eval(vertices.IntPoint(index));
      positive = positive && value > tol;
      negative = negative && value < -tol;
   }
   if (positive == false && negative == false) { return false; }

   const IntegrationRule &interior = IntRules.Get(geometry, 8);
   for (int index = 0; index < interior.GetNPoints(); ++index)
   {
      const real_t value = level_set.Eval(interior.IntPoint(index));
      if ((positive && value < -tol) || (negative && value > tol))
      {
         return true;
      }
   }
   return false;
}

// This is a simple numerical screen, not a proof for arbitrary callbacks.
bool IsZeroAtSamples(const ReferenceLevelSet &level_set,
                     Geometry::Type geometry)
{
   const IntegrationRule &vertices = *Geometries.GetVertices(geometry);
   const IntegrationRule &interior = IntRules.Get(geometry, 7);
   // Exact zero avoids treating a small nonzero level set as degenerate.
   for (int index = 0; index < vertices.GetNPoints(); ++index)
   {
      if (level_set.Eval(vertices.IntPoint(index)) != 0.0) { return false; }
   }
   for (int index = 0; index < interior.GetNPoints(); ++index)
   {
      if (level_set.Eval(interior.IntPoint(index)) != 0.0) { return false; }
   }
   return true;
}

class MomentBackend : public CutQuadratureBackend
{
public:
   std::string Name() const override { return "moment"; }

   CutQuadratureReport CheckSupport(
      Geometry::Type geometry, const CutDomain &domain, int order,
      const IntegrationRule *fixed_points) const override
   {
      auto report = domain.Validate(geometry);
      if (!report.Succeeded()) { return report; }
      if (order < 0)
      {
         return MomentFailure(CutQuadratureReport::Status::InvalidInput,
                              "Negative quadrature order.");
      }
      if (order == 0)
      {
         return MomentFailure(CutQuadratureReport::Status::Unsupported,
                              "Requires positive order.");
      }
      if (geometry != Geometry::SEGMENT && geometry != Geometry::SQUARE &&
          geometry != Geometry::CUBE)
      {
         return MomentFailure(CutQuadratureReport::Status::Unsupported,
                              "Supports only segments / quads / hexes.");
      }
      if (domain.NumConstraints() > 1)
      {
         return MomentFailure(CutQuadratureReport::Status::Unsupported,
                              "Supports only one level-set constraint.");
      }
      if (geometry == Geometry::CUBE &&
          order + (domain.Codimension() ? 0 : 1) > 7)
      {
         return MomentFailure(CutQuadratureReport::Status::Unsupported,
                              "Order exceeds the 3D basis limit.");
      }
      if (fixed_points)
      {
         if (!domain.NumConstraints() || domain.Codimension() ||
             geometry == Geometry::SEGMENT)
         {
            return MomentFailure(CutQuadratureReport::Status::Unsupported,
                                 "Unsupported prescribed moment-fitting "
                                 "nodes.");
         }
         const int needed = SurfaceBasisSize(geometry, order + 1);
         if (fixed_points->GetNPoints() < needed)
         {
            return MomentFailure(CutQuadratureReport::Status::Unsupported,
                                 "Too few prescribed moment-fitting nodes.");
         }
      }
      return {};
   }

   CutQuadratureReport Generate(
      Geometry::Type geometry, const CutDomain &domain, int order,
      CutQuadrature &output, const IntegrationRule *fixed_points) const override
   {
      output.Clear();
      auto report = CheckSupport(geometry, domain, order, fixed_points);
      if (!report.Succeeded()) { return report; }
      if (!domain.NumConstraints())
      {
         output.rule = IntRules.Get(geometry, order);
         output.region = CutQuadrature::Region::Full;
         report.moment_degree = order;
         return report;
      }

      const auto &constraint = domain.GetConstraint(0);
      if (IsZeroAtSamples(constraint.level_set.get(), geometry))
      {
         report.moment_degree = order;
         if (constraint.sign == CutDomain::LevelSetSign::Zero)
         {
            report.status = CutQuadratureReport::Status::DegenerateGeometry;
            report.message = "Level set is zero at all reference samples.";
            return report;
         }
         if (fixed_points)
         {
            output.rule = *fixed_points;
            for (int index = 0; index < output.GetNPoints(); ++index)
            {
               output.rule.IntPoint(index).weight = 0.0;
            }
            // Assignment copies the prescribed rule's gathered weight cache.
            output.rule.InvalidateWeights();
         }
         output.region = CutQuadrature::Region::Empty;
         return report;
      }
      if (HasUnresolvedInteriorSign(constraint.level_set.get(), geometry))
      {
         report.status = CutQuadratureReport::Status::Unsupported;
         report.message = "Moment fitting does not support an interface "
                          "enclosed inside the reference element.";
         report.moment_degree = order;
         return report;
      }

      const real_t sign = constraint.sign == CutDomain::LevelSetSign::Negative ?
                          -1.0 : 1.0;
      Mesh mesh = ReferenceMesh(geometry);
      IsoparametricTransformation transformation;
      mesh.GetElementTransformation(0, &transformation);
      MomentFittingIntRules rules(order, constraint.level_set.get(), sign,
                                  fixed_points);
      if (constraint.sign == CutDomain::LevelSetSign::Zero)
      {
         rules.GetSurfaceIntegrationRule(transformation, output.rule);
      }
      else
      {
         rules.GetVolumeIntegrationRule(transformation, output.rule);
      }
      if (!output.GetNPoints())
      {
         output.Clear();
         report.status = CutQuadratureReport::Status::NumericalFailure;
         report.message = "Moment-rule construction encountered a "
                          "numerical failure.";
         report.moment_degree = order;
         return report;
      }
      if (!HasNonzeroWeight(output.rule))
      {
         output.region = CutQuadrature::Region::Empty;
      }
      else if (constraint.sign != CutDomain::LevelSetSign::Zero &&
               IsFullMomentVolume(constraint.level_set.get(),
                                  constraint.sign, geometry))
      {
         output.region = CutQuadrature::Region::Full;
      }
      else
      {
         output.region = CutQuadrature::Region::Cut;
      }
      report.moment_degree = order;
      return report;
   }
};
#endif

}

std::unique_ptr<CutQuadratureBackend> CreateMomentCutQuadratureBackend()
{
#ifdef MFEM_USE_LAPACK
   return std::unique_ptr<CutQuadratureBackend>(new MomentBackend);
#else
   return nullptr;
#endif
}

}


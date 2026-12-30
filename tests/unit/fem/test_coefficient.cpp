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
#include <limits>
#include <sstream>

using namespace mfem;

TEST_CASE("Piecewise Coefficient", "[Coefficient]")
{
   ConstantCoefficient oneCoef(1.0);
   ConstantCoefficient twoCoef(2.0);
   ConstantCoefficient sixCoef(6.0);
   ConstantCoefficient tenCoef(10.0);

   IsoparametricTransformation T;
   IntegrationPoint ip;

   Array<int> attr;
   Array<Coefficient*> coefs;

   attr.Append(1);
   coefs.Append(&oneCoef);
   attr.Append(6);
   coefs.Append(&sixCoef);

   SECTION("Default Constructor")
   {
      PWCoefficient pw;

      // Verify value of zero for nonexistent attributes
      T.Attribute = 1;
      REQUIRE(pw.Eval(T, ip) == MFEM_Approx(0.0));

      T.Attribute = 2;
      REQUIRE(pw.Eval(T, ip) == MFEM_Approx(0.0));

      // Test nonexistent coefficient removal
      pw.ZeroCoefficient(2);

      // Test adding individual coefficient
      pw.UpdateCoefficient(2, twoCoef);
      T.Attribute = 2;
      REQUIRE(pw.Eval(T, ip) == MFEM_Approx(2.0));

      // Test adding multiple coefficieints
      pw.UpdateCoefficients(attr, coefs);

      T.Attribute = 1;
      REQUIRE(pw.Eval(T, ip) == MFEM_Approx(1.0));

      T.Attribute = 2;
      REQUIRE(pw.Eval(T, ip) == MFEM_Approx(2.0));

      T.Attribute = 6;
      REQUIRE(pw.Eval(T, ip) == MFEM_Approx(6.0));

      // Test replacing coefficient
      pw.UpdateCoefficient(2, tenCoef);
      T.Attribute = 2;
      REQUIRE(pw.Eval(T, ip) == MFEM_Approx(10.0));

      // Test coefficient removal
      pw.ZeroCoefficient(2);
      T.Attribute = 2;
      REQUIRE(pw.Eval(T, ip) == MFEM_Approx(0.0));
   }
   SECTION("Array Constructor")
   {
      PWCoefficient pw(attr, coefs);

      // Verify predefined values
      T.Attribute = 1;
      REQUIRE(pw.Eval(T, ip) == MFEM_Approx(1.0));

      T.Attribute = 2;
      REQUIRE(pw.Eval(T, ip) == MFEM_Approx(0.0));

      T.Attribute = 6;
      REQUIRE(pw.Eval(T, ip) == MFEM_Approx(6.0));

      // Test adding individual coefficient
      pw.UpdateCoefficient(2, twoCoef);
      T.Attribute = 2;
      REQUIRE(pw.Eval(T, ip) == MFEM_Approx(2.0));
   }
}

TEST_CASE("Piecewise Vector Coefficient", "[Coefficient]")
{
   int d = 3;

   Vector v(d); v = 0.0;
   Vector oneVec(d); oneVec = 1.0;
   Vector twoVec(d); twoVec = 2.0;
   Vector sixVec(d); sixVec = 6.0;
   Vector tenVec(d); tenVec = 10.0;

   double oneNorm = oneVec.Norml2();
   double twoNorm = twoVec.Norml2();
   double sixNorm = sixVec.Norml2();
   double tenNorm = tenVec.Norml2();

   VectorConstantCoefficient oneCoef(oneVec);
   VectorConstantCoefficient twoCoef(twoVec);
   VectorConstantCoefficient sixCoef(sixVec);
   VectorConstantCoefficient tenCoef(tenVec);

   IsoparametricTransformation T;
   IntegrationPoint ip;

   Array<int> attr;
   Array<VectorCoefficient*> coefs;

   attr.Append(1);
   coefs.Append(&oneCoef);
   attr.Append(6);
   coefs.Append(&sixCoef);

   SECTION("Default Constructor")
   {
      PWVectorCoefficient pw(d);

      // Verify value of zero for nonexistent attributes
      T.Attribute = 1;
      pw.Eval(v, T, ip);
      REQUIRE(v.Norml2() == MFEM_Approx(0.0));

      T.Attribute = 2;
      pw.Eval(v, T, ip);
      REQUIRE(v.Norml2() == MFEM_Approx(0.0));

      // Test nonexistent coefficient removal
      pw.ZeroCoefficient(2);

      // Test adding individual coefficient
      pw.UpdateCoefficient(2, twoCoef);
      T.Attribute = 2;
      pw.Eval(v, T, ip);
      REQUIRE(v.Norml2() == MFEM_Approx(twoNorm));

      // Test adding multiple coefficieints
      pw.UpdateCoefficients(attr, coefs);

      T.Attribute = 1;
      pw.Eval(v, T, ip);
      REQUIRE(v.Norml2() == MFEM_Approx(oneNorm));

      T.Attribute = 2;
      pw.Eval(v, T, ip);
      REQUIRE(v.Norml2() == MFEM_Approx(twoNorm));

      T.Attribute = 6;
      pw.Eval(v, T, ip);
      REQUIRE(v.Norml2() == MFEM_Approx(sixNorm));

      // Test replacing coefficient
      pw.UpdateCoefficient(2, tenCoef);
      T.Attribute = 2;
      pw.Eval(v, T, ip);
      REQUIRE(v.Norml2() == MFEM_Approx(tenNorm));

      // Test coefficient removal
      pw.ZeroCoefficient(2);
      T.Attribute = 2;
      pw.Eval(v, T, ip);
      REQUIRE(v.Norml2() == MFEM_Approx(0.0));
   }
   SECTION("Array Constructor")
   {
      PWVectorCoefficient pw(d, attr, coefs);

      // Verify predefined values
      T.Attribute = 1;
      pw.Eval(v, T, ip);
      REQUIRE(v.Norml2() == MFEM_Approx(oneNorm));

      T.Attribute = 2;
      pw.Eval(v, T, ip);
      REQUIRE(v.Norml2() == MFEM_Approx(0.0));

      T.Attribute = 6;
      pw.Eval(v, T, ip);
      REQUIRE(v.Norml2() == MFEM_Approx(sixNorm));

      // Test adding individual coefficient
      pw.UpdateCoefficient(2, twoCoef);
      T.Attribute = 2;
      pw.Eval(v, T, ip);
      REQUIRE(v.Norml2() == MFEM_Approx(twoNorm));
   }
}

TEST_CASE("Piecewise Matrix Coefficient", "[Coefficient]")
{
   int d = 3;

   DenseMatrix m(d); m = 0.0;
   DenseMatrix oneMat(d); oneMat = 1.0;
   DenseMatrix twoMat(d); twoMat = 2.0;
   DenseMatrix sixMat(d); sixMat = 6.0;
   DenseMatrix tenMat(d); tenMat = 10.0;

   double oneNorm = oneMat.FNorm();
   double twoNorm = twoMat.FNorm();
   double sixNorm = sixMat.FNorm();
   double tenNorm = tenMat.FNorm();

   MatrixConstantCoefficient oneCoef(oneMat);
   MatrixConstantCoefficient twoCoef(twoMat);
   MatrixConstantCoefficient sixCoef(sixMat);
   MatrixConstantCoefficient tenCoef(tenMat);

   IsoparametricTransformation T;
   IntegrationPoint ip;

   Array<int> attr;
   Array<MatrixCoefficient*> coefs;

   attr.Append(1);
   coefs.Append(&oneCoef);
   attr.Append(6);
   coefs.Append(&sixCoef);

   SECTION("Default Constructor")
   {
      PWMatrixCoefficient pw(d);

      // Verify value of zero for nonexistent attributes
      T.Attribute = 1;
      pw.Eval(m, T, ip);
      REQUIRE(m.FNorm() == MFEM_Approx(0.0));

      T.Attribute = 2;
      pw.Eval(m, T, ip);
      REQUIRE(m.FNorm() == MFEM_Approx(0.0));

      // Test nonexistent coefficient removal
      pw.ZeroCoefficient(2);

      // Test adding individual coefficient
      pw.UpdateCoefficient(2, twoCoef);
      T.Attribute = 2;
      pw.Eval(m, T, ip);
      REQUIRE(m.FNorm() == MFEM_Approx(twoNorm));

      // Test adding multiple coefficieints
      pw.UpdateCoefficients(attr, coefs);

      T.Attribute = 1;
      pw.Eval(m, T, ip);
      REQUIRE(m.FNorm() == MFEM_Approx(oneNorm));

      T.Attribute = 2;
      pw.Eval(m, T, ip);
      REQUIRE(m.FNorm() == MFEM_Approx(twoNorm));

      T.Attribute = 6;
      pw.Eval(m, T, ip);
      REQUIRE(m.FNorm() == MFEM_Approx(sixNorm));

      // Test replacing coefficient
      pw.UpdateCoefficient(2, tenCoef);
      T.Attribute = 2;
      pw.Eval(m, T, ip);
      REQUIRE(m.FNorm() == MFEM_Approx(tenNorm));

      // Test coefficient removal
      pw.ZeroCoefficient(2);
      T.Attribute = 2;
      pw.Eval(m, T, ip);
      REQUIRE(m.FNorm() == MFEM_Approx(0.0));
   }
   SECTION("Array Constructor")
   {
      PWMatrixCoefficient pw(d, attr, coefs);

      // Verify predefined values
      T.Attribute = 1;
      pw.Eval(m, T, ip);
      REQUIRE(m.FNorm() == MFEM_Approx(oneNorm));

      T.Attribute = 2;
      pw.Eval(m, T, ip);
      REQUIRE(m.FNorm() == MFEM_Approx(0.0));

      T.Attribute = 6;
      pw.Eval(m, T, ip);
      REQUIRE(m.FNorm() == MFEM_Approx(sixNorm));

      // Test adding individual coefficient
      pw.UpdateCoefficient(2, twoCoef);
      T.Attribute = 2;
      pw.Eval(m, T, ip);
      REQUIRE(m.FNorm() == MFEM_Approx(twoNorm));
   }
}

TEST_CASE("MatrixArrayVectorCoefficient", "[Coefficient]")
{
   Vector V1(2), V2(2);
   V1(0) = 0.0; V1(1) = 1.0;
   V2(0) = 2.0; V2(1) = 3.0;
   VectorConstantCoefficient Coef1(V1), Coef2(V2);

   IsoparametricTransformation T;
   IntegrationPoint ip;

   MatrixArrayVectorCoefficient mavc(2);
   Vector V(2);

   // Verify zeros for unset rows
   int row = 0;
   mavc.Eval(row, V, T, ip);
   REQUIRE(V(0) == MFEM_Approx(0.0));
   REQUIRE(V(1) == MFEM_Approx(0.0));

   row = 1;
   mavc.Eval(row, V, T, ip);
   REQUIRE(V(0) == MFEM_Approx(0.0));
   REQUIRE(V(1) == MFEM_Approx(0.0));

   DenseMatrix K(2);
   mavc.Eval(K, T, ip);
   REQUIRE(K(0,0) == MFEM_Approx(0.0));
   REQUIRE(K(0,1) == MFEM_Approx(0.0));
   REQUIRE(K(1,0) == MFEM_Approx(0.0));
   REQUIRE(K(1,1) == MFEM_Approx(0.0));

   // Test setting individual rows
   row = 0;
   mavc.Set(row, &Coef1, false);
   mavc.Eval(row, V, T, ip);
   REQUIRE(V(0) == MFEM_Approx(0.0));
   REQUIRE(V(1) == MFEM_Approx(1.0));
   row = 1;
   mavc.Eval(row, V, T, ip);
   REQUIRE(V(0) == MFEM_Approx(0.0));
   REQUIRE(V(1) == MFEM_Approx(0.0));

   mavc.Set(row, &Coef2, false);
   row = 0;
   mavc.Eval(row, V, T, ip);
   REQUIRE(V(0) == MFEM_Approx(0.0));
   REQUIRE(V(1) == MFEM_Approx(1.0));
   row = 1;
   mavc.Eval(row, V, T, ip);
   REQUIRE(V(0) == MFEM_Approx(2.0));
   REQUIRE(V(1) == MFEM_Approx(3.0));

   mavc.Eval(K, T, ip);
   REQUIRE(K(0,0) == MFEM_Approx(0.0));
   REQUIRE(K(0,1) == MFEM_Approx(1.0));
   REQUIRE(K(1,0) == MFEM_Approx(2.0));
   REQUIRE(K(1,1) == MFEM_Approx(3.0));

}

TEST_CASE("Symmetric Matrix Coefficient", "[Coefficient]")
{
   int d = 3;
   int qfdim = d*(d+1)/2;

   Vector values(qfdim);
   values.Randomize();

   // Create symmetric matrix initialized w/ values
   DenseSymmetricMatrix symMat(values.GetData(), d);

   SymmetricMatrixConstantCoefficient symCoeff(symMat);

   // Make mesh of size 1
   Mesh m = Mesh::MakeCartesian1D(1);

   // Define qspace on mesh w/ 1 integration point
   QuadratureSpace qspace(&m, 1);

   // Define qf
   QuadratureFunction qf(qspace, qfdim);

   symCoeff.ProjectSymmetric(qf);

   // Require equality
   REQUIRE(qf.DistanceTo(values) == MFEM_Approx(0.0));
}

TEST_CASE("Piecewise Constant Coefficient", "[Coefficient]")
{
   Mesh mesh("../../data/beam-quad.mesh");

   QuadratureSpace qs(&mesh, 2);
   FaceQuadratureSpace qs_f(mesh, 2, FaceType::Boundary);
   QuadratureFunction qf(qs);
   QuadratureFunction qf_f(qs_f);

   Vector values({1.0, 2.0, 3.0});
   PWConstCoefficient coeff(values);

   coeff.Project(qf);
   for (int e = 0; e < mesh.GetNE(); ++e)
   {
      Vector vals;
      qf.GetValues(e, vals);
      const int a = mesh.GetAttribute(e);
      for (const real_t val : vals)
      {
         REQUIRE(val == a);
      }
   }

   coeff.Project(qf_f);
   for (int be = 0; be < mesh.GetNBE(); ++be)
   {
      const int f = mesh.GetBdrElementFaceIndex(be);
      const int bf = mesh.GetInvFaceIndices(FaceType::Boundary).at(f);
      Vector vals;
      qf_f.GetValues(bf, vals);
      const int a = mesh.GetBdrAttribute(be);
      for (const real_t val : vals)
      {
         REQUIRE(val == a);
      }
   }
}

TEST_CASE("Grid function projection onto refined element quadrature",
          "[Coefficient][LOR][GPU]")
{
   Mesh mesh = Mesh::MakeCartesian2D(2, 2, Element::QUADRILATERAL);
   Mesh refined = Mesh::MakeRefined(mesh, 2, BasisType::GaussLobatto);
   H1_FECollection collection(2, 2);
   const bool use_refined = GENERATE(false, true);
   CAPTURE(use_refined);
   QuadratureSpace quadrature(use_refined ? &refined : &mesh, 3);

   auto check = [&](auto &analytic)
   {
      const int vdim = analytic.GetCoefficientSize();
      FiniteElementSpace space(&mesh, &collection, vdim);
      GridFunction field(&space);
      field.ProjectCoefficient(analytic);
      QuadratureFunction actual(quadrature, vdim), expected(quadrature, vdim);
      actual = -1.0;
      actual.ProjectGridFunction(field);
      analytic.Project(expected);
      actual -= expected;
      REQUIRE(actual.Normlinf() < 32 * std::numeric_limits<real_t>::epsilon());
   };

   SECTION("Scalar material")
   {
      FunctionCoefficient analytic([](const Vector &point)
      { return 1.0 + point[0] + 2.0 * point[1]; });
      check(analytic);
   }
   SECTION("Vector field")
   {
      VectorFunctionCoefficient analytic(2, [](const Vector &pt, Vector &value)
      {
         value[0] = 1.0 + pt[0] + 2.0 * pt[1];
         value[1] = 3.0 - pt[0] * pt[1];
      });
      check(analytic);
   }
}

TEST_CASE("Sample projection preserves quadrature space ownership",
          "[Coefficient][QuadratureFunction][GPU]")
{
   const int components = GENERATE(1, 3);
   Mesh mesh = Mesh::MakeCartesian2D(1, 1, Element::QUADRILATERAL);
   QuadratureSpace sampling(&mesh, 3);
   QuadratureFunction original(sampling, components);
   original = 2.0;
   std::stringstream serialized;
   original.Save(serialized);
   QuadratureFunction source(&mesh, serialized);
   serialized.seekg(0);
   QuadratureFunction destination(&mesh, serialized), empty;
   auto *owned_space = destination.GetSpace();
   REQUIRE(owned_space != source.GetSpace());
   destination = 0.0;
   const auto check = [&](CoefficientBase &coefficient)
   {
      coefficient.Project(destination);
      REQUIRE(destination.GetSpace() == owned_space);
      REQUIRE(destination.OwnsSpace());
      REQUIRE(source.OwnsSpace());
      coefficient.Project(empty);
      REQUIRE(empty.GetSpace() == source.GetSpace());
      REQUIRE_FALSE(empty.OwnsSpace());
      source.HostRead();
      for (const auto *result : {&destination, &empty})
      {
         REQUIRE(result->GetVDim() == components);
         result->HostRead();
         REQUIRE(result->DistanceTo(source) == MFEM_Approx(0.0));
      }
      source = 7.0;
      REQUIRE(destination.Min() == MFEM_Approx(2.0));
      REQUIRE(empty.Min() == MFEM_Approx(2.0));
   };
   if (components == 1)
   {
      QuadratureFunctionCoefficient coefficient(source);
      check(coefficient);
   }
   else
   {
      VectorQuadratureFunctionCoefficient coefficient(source);
      check(coefficient);
   }
}

TEST_CASE("Sample projection compares derived quadrature layouts",
          "[Coefficient][QuadratureFunction][GPU]")
{
   struct SampleSpace : QuadratureSpace
   {
      using QuadratureSpace::QuadratureSpace;
      bool reverse_entities = false, reverse_points = false;
      ElementTransformation *GetTransformation(int entity) override
      {
         return QuadratureSpace::GetTransformation(
                   reverse_entities ? ne-1-entity : entity);
      }
      int GetEntityIndex(const ElementTransformation &transformation) const override
      {
         const int entity = QuadratureSpace::GetEntityIndex(transformation);
         return reverse_entities ? ne-1-entity : entity;
      }
      int GetPermutedIndex(int entity, int point) const override
      {
         return reverse_points ? GetIntRule(entity).GetNPoints()-1-point : point;
      }
   };
   Mesh mesh = Mesh::MakeCartesian2D(2, 1, Element::QUADRILATERAL);
   QuadratureSpace standard(&mesh, 3);
   SampleSpace first(&mesh, 3), second(&mesh, 3);
   REQUIRE(standard.HasSameSampling(first));
   REQUIRE(first.HasSameSampling(standard));
   REQUIRE(first.HasSameSampling(second));
   QuadratureFunction source(first), result(second);
   source = 3.0;
   result.CopyValues(source);
   REQUIRE(result.Min() == 3.0);
   CoefficientVector reference(second);
   reference.MakeRef(source);
   REQUIRE(reference.HostRead() == source.HostRead());

   struct SampleFaces : FaceQuadratureSpace
   {
      using FaceQuadratureSpace::FaceQuadratureSpace;
   };
   FaceQuadratureSpace faces(mesh, 3, FaceType::Boundary);
   SampleFaces derived_faces(mesh, 3, FaceType::Boundary);
   REQUIRE(faces.HasSameSampling(derived_faces));
   REQUIRE(derived_faces.HasSameSampling(faces));

   SECTION("Different entity order") { second.reverse_entities = true; }
   SECTION("Different point order") { second.reverse_points = true; }
   REQUIRE_FALSE(first.HasSameSampling(second));
   REQUIRE_FALSE(second.HasSameSampling(first));
   first.reverse_entities = second.reverse_entities;
   first.reverse_points = second.reverse_points;
   REQUIRE(first.HasSameSampling(second));
}

TEST_CASE("Sample projection honors selected vector components",
          "[Coefficient][QuadratureFunction][GPU]")
{
   const int first = GENERATE(0, 1);
   const int count = GENERATE(1, 2);
   Mesh mesh = Mesh::MakeCartesian2D(2, 1, Element::QUADRILATERAL);
   QuadratureSpace space(&mesh, 3);
   QuadratureFunction source(space, 3), result;
   auto *values = source.HostWrite();
   for (int entry = 0; entry < source.Size(); ++entry) { values[entry] = entry; }
   VectorQuadratureFunctionCoefficient coefficient(source);
   CoefficientVector vector(space);
   coefficient.Project(vector);
   REQUIRE(vector.HostRead() == source.HostRead());
   coefficient.SetComponent(first, count);
   coefficient.Project(vector);
   coefficient.Project(result);
   REQUIRE(result.GetSpace() == &space);
   REQUIRE_FALSE(result.OwnsSpace());
   REQUIRE(result.GetVDim() == count);
   REQUIRE(vector.GetVDim() == count);
   coefficient.Project(source);
   const Vector *outputs[] = {&vector, &result, &source};
   for (const Vector *output : outputs)
   {
      REQUIRE(output->Size() == count*space.GetSize());
      const auto *samples = output->HostRead();
      for (int entry = 0; entry < output->Size(); ++entry)
      {
         REQUIRE(samples[entry] == 3*(entry/count) + first + entry%count);
      }
   }
}

#ifdef MFEM_USE_EXCEPTIONS
TEST_CASE("Sample projection requires matching ordered points",
          "[Coefficient][QuadratureFunction][GPU]")
{
   Mesh mesh = Mesh::MakeCartesian2D(1, 1, Element::QUADRILATERAL);
   const auto &rule = IntRules.Get(Geometry::SQUARE, 3);
   IntegrationRule copy(rule);
   const bool permute = GENERATE(false, true);
   if (permute)
   {
      auto *points = copy.HostReadWrite();
      std::swap(points[0].x, points[1].x);
   }
   QuadratureSpace original(mesh, rule), other(mesh, copy);
   QuadratureFunction source(original), destination(other);
   source = 4.0;
   QuadratureFunctionCoefficient coefficient(source);
   CoefficientVector reference(other, CoefficientStorage::CONSTANTS);
   if (permute)
   {
      REQUIRE_THROWS_AS(coefficient.Project(destination), ErrorException);
      REQUIRE_THROWS_AS(coefficient.Project(reference), ErrorException);
      REQUIRE(destination.GetSpace() == &other);
   }
   else
   {
      coefficient.Project(destination);
      coefficient.Project(reference);
      REQUIRE(destination.GetSpace() == &other);
      destination.HostRead();
      source.HostRead();
      REQUIRE(destination.DistanceTo(source) == MFEM_Approx(0.0));
      REQUIRE(reference.Size() == source.Size());
   }
}
#endif

TEST_CASE("Project Sum/Product/Ratio Coefficients", "[Coefficient][GPU]")
{
   // Small mesh with a few elements
   Mesh mesh = Mesh::MakeCartesian2D(2, 2, Element::QUADRILATERAL);

   // Use low-order quadrature space so qf has a few points
   QuadratureSpace qs(&mesh, 2);

   QuadratureFunction qf1(qs);
   qf1.Randomize();
   QuadratureFunctionCoefficient qf_coeff_1(qf1);

   QuadratureFunction qf2(qs);
   qf2.Randomize();
   QuadratureFunctionCoefficient qf_coeff_2(qf2);

   auto check_coeff = [&](Coefficient &coeff)
   {
      QuadratureFunction qf(qs);
      coeff.Project(qf);
      qf.HostRead();
      Vector vals;
      for (int e = 0; e < qs.GetNE(); ++e)
      {
         const IntegrationRule &ir = qs.GetIntRule(e);
         ElementTransformation &T = *qs.GetTransformation(e);
         qf.GetValues(e, vals);
         for (int iq = 0; iq < ir.Size(); ++iq)
         {
            const real_t val = coeff.Eval(T, ir[iq]);
            REQUIRE(val == MFEM_Approx(AsConst(vals)[iq]));
         }
      }
   };

   SECTION("SumCoefficient")
   {
      SumCoefficient s1(2.2, qf_coeff_2, 3.3, 4.4);
      SumCoefficient s2(qf_coeff_1, qf_coeff_2, 3.3, 4.4);

      check_coeff(s1);
      check_coeff(s2);
   }

   SECTION("ProductCoefficient")
   {
      ProductCoefficient p1(2.2, qf_coeff_2);
      ProductCoefficient p2(qf_coeff_1, qf_coeff_2);

      check_coeff(p1);
      check_coeff(p2);
   }

   SECTION("RatioCoefficient")
   {
      RatioCoefficient r1(1.1, qf_coeff_2);
      RatioCoefficient r2(qf_coeff_1, 2.2);
      RatioCoefficient r3(qf_coeff_1, qf_coeff_2);

      check_coeff(r1);
      check_coeff(r2);
      check_coeff(r3);

      r1.SetBConst(2.2);
      check_coeff(r1);
   }
}

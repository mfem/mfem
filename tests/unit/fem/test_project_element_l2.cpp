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

TEST_CASE("ELEMENT_L2 ProjectCoefficient Vector FE Surface Mesh",
          "[GridFunction]")
{
   const int order = GENERATE(1, 2, 3);
   const bool nd = GENERATE(true, false);
   const auto type = GENERATE(Element::TRIANGLE, Element::QUADRILATERAL);
   CAPTURE(order, nd, type);

   // The plane z = x + y/2
   Mesh mesh = Mesh::MakeCartesian2D(2, 2, type);
   mesh.SetCurvature(1, false, 3);
   mesh.Transform([](const Vector &x, Vector &y)
   {
      y = x;
      y(2) = x(0) + 0.5*x(1);
   });

   std::unique_ptr<FiniteElementCollection> fec;
   if (nd) { fec.reset(new ND_FECollection(order, mesh.Dimension())); }
   else { fec.reset(new RT_FECollection(order - 1, mesh.Dimension())); }
   FiniteElementSpace fes(&mesh, fec.get());

   // The projection keeps the tangential part, which is in both spaces
   Vector tangent({1.0, 2.0, 2.0}), normal({-1.0, -0.5, 1.0}), sum(3);
   add(tangent, normal, sum);
   VectorConstantCoefficient coeff(sum), expected(tangent);

   GridFunction gf(&fes);
   gf.ProjectCoefficient(coeff, ProjectType::ELEMENT_L2);

   REQUIRE(gf.ComputeL2Error(expected) == MFEM_Approx(0.0));
}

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

} // namespace project_element_l2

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

#ifndef MFEM_ANISO_TEST_UTILS_HPP
#define MFEM_ANISO_TEST_UTILS_HPP

#include "mfem.hpp"
#include "unit_tests.hpp"

#ifdef MFEM_USE_MPI
namespace mfem
{
namespace anisotropic_test
{
/// Average the element's vertex coordinates along a physical axis.
inline real_t ElementCenter(const Mesh &mesh, int element, int axis)
{
   Array<int> vertices;
   mesh.GetElementVertices(element, vertices);
   real_t sum = 0;
   for (int vertex : vertices) { sum += mesh.GetVertex(vertex)[axis]; }
   return sum / vertices.Size();
}

/// Check that parallel H1 constraints reproduce a quadratic polynomial in 3D.
inline void CheckQuadraticH1Reproduction(ParMesh &mesh)
{
   mesh.ExchangeFaceNbrData();
   H1_FECollection collection(2, 3);
   ParFiniteElementSpace space(&mesh, &collection);
   ParGridFunction field(&space);
   FunctionCoefficient polynomial([](const Vector &p)
   { return 1.0 + p(0)*p(1) + p(2)*p(2); });
   field.ProjectCoefficient(polynomial);
   Vector true_field(space.GetTrueVSize());
   space.GetRestrictionMatrix()->Mult(field, true_field);
   space.GetProlongationMatrix()->Mult(true_field, field);
   CHECK(field.ComputeL2Error(polynomial) < 1e-10);
}
}
}
#endif // MFEM_USE_MPI

#endif // MFEM_ANISO_TEST_UTILS_HPP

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

/// Test registration and dispatch of a higher-order batched LOR kernel.

#include "mfem.hpp"
#include "unit_tests.hpp"

#include "fem/lor/lor_batched_kernels.hpp"

// Defined in test_lor_dg.cpp; compares against an independently assembled
// DG LOR diffusion preconditioner.
void TestBatchedLOR_DG(mfem::Mesh &mesh, int order);

TEST_CASE("Batched LOR Kernel Specializations", "[Specializations][LOR][CUDA]")
{
   using namespace mfem;
   using namespace mfem::internal;

   Mesh mesh = Mesh::MakeCartesian2D(2, 1, Element::QUADRILATERAL);
   DG_FECollection fec(6, 2, BasisType::GaussLobatto);
   FiniteElementSpace fes(&mesh, &fec);
   BilinearForm a(&fes);
   a.AddDomainIntegrator(new DiffusionIntegrator);

   REQUIRE_FALSE(BatchedLORAssembly::FormIsSupported(a));
   using Kernels = BatchedLORAssemblyKernels<BatchedLOR_DG>::AssembleKernels;
   Kernels::Specialization<2,6>::Add();
   REQUIRE(BatchedLORAssembly::FormIsSupported(a));

   // Registering a 2D DG kernel must not enable other dimensions or families.
   Mesh mesh3d = Mesh::MakeCartesian3D(1, 1, 1, Element::HEXAHEDRON);
   DG_FECollection fec3d(6, 3, BasisType::GaussLobatto);
   FiniteElementSpace fes3d(&mesh3d, &fec3d);
   BilinearForm a3d(&fes3d);
   a3d.AddDomainIntegrator(new DiffusionIntegrator);
   REQUIRE_FALSE(BatchedLORAssembly::FormIsSupported(a3d));

   H1_FECollection h1fec(6, 2);
   FiniteElementSpace h1fes(&mesh, &h1fec);
   BilinearForm h1a(&h1fes);
   h1a.AddDomainIntegrator(new DiffusionIntegrator);
   REQUIRE_FALSE(BatchedLORAssembly::FormIsSupported(h1a));

   // Exercise LORDiscretization, including its choice of assembly path.
   TestBatchedLOR_DG(mesh, 6);
}

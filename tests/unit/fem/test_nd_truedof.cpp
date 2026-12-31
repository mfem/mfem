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

#include "unit_tests.hpp"
#include "mfem.hpp"

using namespace mfem;

#ifdef MFEM_USE_MPI

TEST_CASE("Parallel ND Dof TrueDof Matrix",
          "[Parallel][ParFiniteElementSpace][ND]")
{
   if (Mpi::WorldSize() < 2)
   {
      SUCCEED("Requires at least two MPI ranks.");
      return;
   }

   const int order = GENERATE(2, 3);
   const int vdim = GENERATE(1, 2, 3);
   const Ordering::Type ordering =
      GENERATE(Ordering::byNODES, Ordering::byVDIM);
   CAPTURE(order, vdim, ordering);

   Mesh serial = Mesh::MakeCartesian3D(2, 2, 2, Element::TETRAHEDRON);
   Array<int> part(serial.GetNE());
   for (int i = 0; i < part.Size(); i++) { part[i] = i % Mpi::WorldSize(); }
   ParMesh pmesh(MPI_COMM_WORLD, serial, part.GetData());

   ND_FECollection nd(order, 3);
   ParFiniteElementSpace fes_scalar(&pmesh, &nd);
   ParFiniteElementSpace fes_vec(&pmesh, &nd, vdim, ordering);

   HypreParMatrix *P_scalar = fes_scalar.Dof_TrueDof_Matrix();
   HypreParMatrix *P_vec = fes_vec.Dof_TrueDof_Matrix();
   REQUIRE(P_vec->GetGlobalNumRows() == fes_vec.GlobalVSize());
   REQUIRE(P_vec->GetGlobalNumCols() == fes_vec.GlobalTrueVSize());

   // Deterministic scalar true vector, with distinct values per vector
   // component in the corresponding vector true vector.
   Vector x_scalar(fes_scalar.GetTrueVSize());
   x_scalar = 0.0;
   for (int i = 0; i < fes_scalar.GetVSize(); i++)
   {
      int ltd = fes_scalar.GetLocalTDofNumber(i);
      if (ltd >= 0)
      {
         HYPRE_BigInt g = fes_scalar.GetGlobalTDofNumber(i);
         x_scalar[ltd] = 1.0 + double((long long)(g % 17)) / 16.0;
      }
   }
   Vector y_scalar(fes_scalar.GetVSize());
   P_scalar->Mult(x_scalar, y_scalar);

   // P_scalar * 1 gives the row sums for the constant scalar field; the shared
   // face rows are transformed, so their row sums need not equal one.
   Vector x_one(fes_scalar.GetTrueVSize());
   x_one = 1.0;
   Vector y_one(fes_scalar.GetVSize());
   P_scalar->Mult(x_one, y_one);

   Vector x_vec(fes_vec.GetTrueVSize());
   x_vec = 0.0;
   for (int i = 0; i < fes_scalar.GetVSize(); i++)
   {
      int ltd = fes_scalar.GetLocalTDofNumber(i);
      if (ltd < 0) { continue; }
      for (int vd = 0; vd < vdim; vd++)
      {
         int vi = fes_vec.DofToVDof(i, vd);
         int ltd_v = fes_vec.GetLocalTDofNumber(vi);
         REQUIRE(ltd_v >= 0);
         x_vec[ltd_v] = x_scalar[ltd] + 3.0 * vd;
      }
   }
   Vector y_vec(fes_vec.GetVSize());
   P_vec->Mult(x_vec, y_vec);

   Vector y_expected(fes_vec.GetVSize());
   y_expected = 0.0;
   for (int i = 0; i < fes_scalar.GetVSize(); i++)
   {
      for (int vd = 0; vd < vdim; vd++)
      {
         int vi = fes_vec.DofToVDof(i, vd);
         y_expected[vi] = y_scalar[i] + 3.0 * vd * y_one[i];
      }
   }
   y_vec -= y_expected;
   REQUIRE(y_vec.Normlinf() == MFEM_Approx(0.0));
}

#endif // MFEM_USE_MPI

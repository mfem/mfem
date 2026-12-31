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

TEST_CASE("FA reassembly retains sorted sparse storage",
          "[PartialAssembly][GPU]")
{
   const int dim = GENERATE(2, 3);
   Mesh mesh = dim == 2 ?
               Mesh::MakeCartesian2D(2, 2, Element::QUADRILATERAL) :
               Mesh::MakeCartesian3D(2, 2, 2, Element::HEXAHEDRON);
   H1_FECollection collection(2, dim);
   FiniteElementSpace space(&mesh, &collection);
   ConstantCoefficient coefficient(1.0);
   BilinearForm form(&space);
   form.SetAssemblyLevel(AssemblyLevel::FULL);
   form.EnableSparseMatrixSorting(true);
   form.AddDomainIntegrator(new DiffusionIntegrator(coefficient));
   form.Assemble();
   SparseMatrix &matrix = form.SpMat();
   const int *rows = matrix.HostReadI();
   const int *columns = matrix.HostReadJ();
   const real_t *values = matrix.HostReadData();
   for (const real_t value : {3.0, 0.5, 1.0})
   {
      CAPTURE(dim, value);
      coefficient.constant = value;
      form.Update();
      form.Assemble();
      REQUIRE(&form.SpMat() == &matrix);
      REQUIRE(matrix.HostReadI() == rows);
      REQUIRE(matrix.HostReadJ() == columns);
      REQUIRE(matrix.HostReadData() == values);
      REQUIRE(matrix.ColumnsAreSorted());

      BilinearForm reference(&space);
      reference.SetAssemblyLevel(AssemblyLevel::FULL);
      reference.EnableSparseMatrixSorting(true);
      reference.AddDomainIntegrator(new DiffusionIntegrator(coefficient));
      reference.Assemble();
      const SparseMatrix &expected = reference.SpMat();
      REQUIRE(matrix.NumNonZeroElems() == expected.NumNonZeroElems());
      const int *expected_rows = expected.HostReadI();
      const int *expected_columns = expected.HostReadJ();
      const real_t *expected_values = expected.HostReadData();
      for (int row = 0; row <= matrix.Height(); ++row)
      {
         REQUIRE(rows[row] == expected_rows[row]);
      }
      for (int entry = 0; entry < matrix.NumNonZeroElems(); ++entry)
      {
         REQUIRE(columns[entry] == expected_columns[entry]);
         REQUIRE(values[entry] == MFEM_Approx(expected_values[entry]));
      }
   }
}

TEST_CASE("FA Determinism", "[PartialAssembly][GPU]")
{
   const int order = 3;
   const char *mesh_filename = "../../data/star-q3.mesh";

   Mesh mesh = Mesh::LoadFromFile(mesh_filename);

   const int dim = mesh.Dimension();

   H1_FECollection fec(order, dim);
   FiniteElementSpace fes(&mesh, &fec);

   Vector x, b_reference;

   const int ntrials = 2;
   for (int i = 0; i < ntrials; ++i)
   {
      BilinearForm a(&fes);
      a.AddDomainIntegrator(new DiffusionIntegrator);
      a.SetAssemblyLevel(AssemblyLevel::FULL);
      a.EnableSparseMatrixSorting(Device::Allows(~Backend::CPU_MASK));
      a.Assemble();
      a.Finalize();

      SparseMatrix &A = a.SpMat();
      const int n = A.Height();

      if (x.Size() == 0)
      {
         x.SetSize(n);
         x.Randomize(1);
      }

      Vector b(n);
      A.Mult(x, b);

      if (b_reference.Size() == 0)
      {
         b_reference = b;
      }
      else
      {
         b -= b_reference;
         REQUIRE(b.Normlinf() == 0.0);
      }
   }
}
